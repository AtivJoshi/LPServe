"""CPU tensors through the model runner in the CUDA-enabled LPServe environment."""

import unittest
from unittest import mock

import torch

import test_lp_scheduler as lpt
from test_adapted_vllm_scheduler import (
    BLOCK_SIZE,
    _assert_conserved,
    _Harness,
    setUpModule,
    tearDownModule,
)

from sarathi.model_executor.attention.flash_attention_wrapper import (
    FlashAttentionWrapper,
)
from sarathi.model_executor.layers import sampler as sampler_module
from sarathi.model_executor.model_runner import ModelRunner

VOCAB = 128
SHIFT = 50


class PackingAndSamplingTest(unittest.TestCase):
    """Synthetic forward: hidden row = one-hot(input token); the embedding
    maps token t to logit row (t + SHIFT) % VOCAB, so greedy sampling returns
    ``(last input token of the request + SHIFT) % VOCAB``. The tensor-parallel
    gather is stubbed with its single-rank identity."""

    def _forward(self, h, outputs):
        h.engine_seqs.on_schedule(outputs)
        _, metadata = h.worker_seqs.on_schedule(outputs)
        runner = ModelRunner.__new__(ModelRunner)
        runner.device = torch.device("cpu")
        tokens, positions = runner._prepare_inputs(metadata)
        attention = FlashAttentionWrapper.__new__(FlashAttentionWrapper)
        attention.device = torch.device("cpu")
        attention.block_size = BLOCK_SIZE
        attention.begin_forward(metadata)
        hidden = torch.nn.functional.one_hot(tokens, VOCAB).float()
        embedding = torch.zeros(VOCAB, VOCAB)
        for t in range(VOCAB):
            embedding[(t + SHIFT) % VOCAB, t] = 1.0
        with mock.patch.object(sampler_module,
                               "gather_from_tensor_model_parallel_region",
                               lambda x: x):
            samples = sampler_module.Sampler(embedding, VOCAB)(hidden, metadata)
        h.worker_seqs.on_step_completed(outputs, samples)
        h.engine_seqs.on_step_completed(outputs, samples)
        h.scheduler.on_step_completed()
        return metadata, tokens.tolist(), positions.tolist(), attention, samples

    def test_mixed_batch_rows_and_samples_follow_requests(self):
        h = _Harness(num_gpu_blocks=8, max_num_seqs=3, max_num_batched_tokens=8)
        a = h.add(0, 3, 1.0, 3, token_offset=10)
        b = h.add(1, 4, 1.0, 3, token_offset=20)
        outputs = h.schedule(10.0)
        self.assertEqual(lpt._emitted(outputs), [(0, 3), (1, 4)])
        self._forward(h, outputs)
        c = h.add(2, 6, 1.0, 3, token_offset=40)
        outputs = h.schedule(11.0)
        # Selection order is A, B (decodes) then C; layout puts C first.
        self.assertEqual([a.seq_id for a in h.proposals[0].actions], [0, 1, 2])
        self.assertEqual(lpt._emitted(outputs), [(2, 6), (0, 0), (1, 0)])
        metadata, tokens, positions, attn, samples = self._forward(h, outputs)
        self.assertEqual([m.seq.seq_id for m in metadata], [2, 0, 1])
        # Prompt-first packing: C's 6 prompt tokens, then A's and B's last
        # prompt tokens (final-prefill samples were discarded), then padding.
        self.assertEqual(tokens, [40, 41, 42, 43, 44, 45, 12, 23])
        self.assertEqual(positions, [0, 1, 2, 3, 4, 5, 2, 3])
        worker = {i: h.worker_seqs.get_seq(i) for i in (0, 1, 2)}
        self.assertEqual(attn.prefill_query_lens, [6])
        self.assertEqual([t.tolist() for t in attn.prefill_cache_lens], [[0]])
        self.assertEqual(attn.prefill_block_tables[0].tolist(),
                         [h.worker_seqs.block_manager.get_block_table(worker[2])])
        self.assertEqual(attn.decode_cache_len.tolist(), [2, 3])
        self.assertEqual(
            attn.decode_block_table.tolist(),
            [h.worker_seqs.block_manager.get_block_table(worker[0]),
             h.worker_seqs.block_manager.get_block_table(worker[1])])
        # Samples keep metadata order and each request's own last row.
        self.assertEqual([(s.seq_id, s.output_token) for s in samples],
                         [(2, 45 + SHIFT), (0, 12 + SHIFT), (1, 23 + SHIFT)])
        # Native completion: C's final-prefill sample is discarded (inherited);
        # A and B append their own tokens.
        self.assertEqual(a.get_output_token_ids(), [12 + SHIFT])
        self.assertEqual(b.get_output_token_ids(), [23 + SHIFT])
        self.assertEqual(h.engine_seqs.get_seq(2).get_output_len(), 0)
        self.assertTrue(h.engine_seqs.get_seq(2).prompt_processing_finished)
        for i in (0, 1, 2):
            self.assertEqual(lpt._seq_fingerprint(worker[i]),
                             lpt._seq_fingerprint(h.engine_seqs.get_seq(i)))
        # Next decode step feeds each request its own sampled token.
        outputs = h.schedule(12.0)
        self.assertEqual(lpt._emitted(outputs), [(0, 0), (1, 0), (2, 0)])
        _, tokens, positions, _, samples = self._forward(h, outputs)
        self.assertEqual(tokens[:3], [12 + SHIFT, 23 + SHIFT, 45])
        self.assertEqual(positions[:3], [3, 4, 5])
        self.assertEqual([(s.seq_id, s.output_token) for s in samples],
                         [(0, (12 + 2 * SHIFT) % VOCAB),
                          (1, (23 + 2 * SHIFT) % VOCAB), (2, 45 + SHIFT)])
        _assert_conserved(self, h)


if __name__ == "__main__":
    unittest.main()
