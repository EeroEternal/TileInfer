from tileinfer.observ import inference


def setup_function():
    inference.reset()


def test_step_percentiles_and_per_token_bytes():
    for i in range(5):
        with inference.step("decode", tokens=8, seqs=8, graph_hit=True):
            pass
    inference.record_hbm("matmul", read_bytes=1e9, write_bytes=2e8)
    inference.record_launch(10)
    snap = inference.snapshot()
    dec = snap["steps"]["decode"]
    assert dec["steps"] == 5
    assert dec["tokens"] == 40
    assert dec["tokens_per_step"] == 8
    assert dec["host_ms"]["p50"] >= 0
    assert snap["hbm"]["total_read_gb"] == 1.0
    assert snap["hbm"]["read_gb_per_token"] == 0.025
    assert snap["graph"]["hits"] == 5
    assert snap["launches_per_step"] == 2.0


def test_classify_and_profile_ingest():
    assert inference.classify_op("aclnnGroupedMatmulV5") == "matmul"
    assert inference.classify_op("aclnnIndexSelect") == "gather"
    assert inference.classify_op("HcclAllReduce") == "comm"
    assert inference.classify_op("aclnnMul") == "elementwise"
    inference.ingest_profile(
        {
            "ops": [
                {"name": "aclnnGroupedMatmulV5", "calls": 2, "duration_us": 100,
                 "read_bytes": 1e8, "write_bytes": 1e7},
                {"name": "aclnnMul", "calls": 1, "duration_us": 20,
                 "read_bytes": 2e7, "write_bytes": 2e7},
            ]
        },
        tokens=1024,
    )
    snap = inference.snapshot()
    assert snap["hbm"]["by_class"]["matmul"]["read_gb"] == 0.1
    assert snap["hbm"]["by_class"]["elementwise"]["read_gb"] == 0.02
    assert snap["launches"] == 3
