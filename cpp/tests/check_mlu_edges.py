# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Additional native-path cases independent of the default dispatch baseline."""

import sys
import traceback

import torch
from check_mlu import B, g, native, run, sync


def probe(name, fn, *args, **kwargs):
    count = native._mlu_native_calls(name)
    fn(*args, **kwargs)
    sync()
    assert native._mlu_native_calls(name) > count, name
    print("PASS_EDGE", name, fn.__name__, args[:3])


def main():
    import tests.test_gumbel_sample as gum
    import tests.test_rejection_sampler as reject

    assert torch.mlu.device_count() == 1 and "590" in torch.mlu.get_device_name(0)
    assert g.gumbel_sample.__cpp_impl__ is native.gumbel_sample
    print("EDGE_DEVICE", torch.mlu.get_device_properties(0), native.__file__)
    assert len(native._mlu_modules) == 39
    bad = []

    def trial(name, fn, *args):
        try:
            probe(name, fn, *args)
        except Exception:
            traceback.print_exc()
            print("FAIL_EDGE", name, fn.__name__, args)
            bad.append(name)

    from unittest.mock import patch

    with torch.no_grad(), patch.object(gum, "gumbel_sample", g.gumbel_sample):
        for width in (7, 1024, 1025, 4097):
            trial(
                "gumbel_sample",
                gum.test_positive_temperature_matches_independent_oracle,
                B,
                width,
            )
        # A non-contiguous logits row deliberately stays on the original path.
        before = native._mlu_native_calls("gumbel_sample")
        gum.test_greedy_boundaries_and_negative_request_mapping(1025)
        assert native._mlu_native_calls("gumbel_sample") == before
        print("PASS_FALLBACK strided_gumbel")
        from tests.test_grouped_topk import _torch_padding_routing_reference

        for groups, experts, keep, k in [
            (1, 64, 1, 1),
            (1, 64, 1, 8),
            (4, 16, 2, 2),
            (8, 256, 4, 8),
        ]:
            for scoring in [0, 1]:
                torch.manual_seed(1729)
                x = torch.randn(51, experts)
                bias = torch.randn(experts) * 0.1
                x[0].zero_()
                args = (groups, keep, k, True, 2.0, bias, scoring)
                gold, ids = _torch_padding_routing_reference(x, *args)
                before = native._mlu_native_calls("grouped_topk")
                val, idx = g.grouped_topk(
                    x.to("mlu"), groups, keep, k, True, 2.0, bias.to("mlu"), scoring
                )
                assert native._mlu_native_calls("grouped_topk") == before + 1
                torch.testing.assert_close(idx.cpu(), ids, atol=0, rtol=0)
                torch.testing.assert_close(val.cpu(), gold, atol=2e-5, rtol=2e-4)
                print("PASS_ROUTE", groups, experts, keep, k, scoring)

        trial(
            "rejection_sample",
            reject.test_rejection_sample_greedy_prefix_and_bonus,
            (1, 3),
        )
        trial("rejection_sample", reject.test_rejection_sample_zero_k_bonus)
        for name in sys.argv[1:] or list(native._mlu_modules):
            for m in [4, 64]:
                try:
                    run(name, m, B, False, native_only=True)
                except Exception:
                    print("FAIL_NATIVE", name, m)
                    traceback.print_exc()
                    bad.append(name)
                    break
    print("EDGE_FAILURES", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
