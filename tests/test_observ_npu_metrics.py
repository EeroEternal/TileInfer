import csv
from pathlib import Path

from tileinfer.observ.npu_metrics import aggregate_op_rows, read_op_summary


def _write(path: Path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_aggregate_scales_main_mem_and_merges_calls():
    rows = [
        {
            "Op Name": "GroupedMatmulV5",
            "Task Duration(us)": "1000",
            "aic_main_mem_read_bw(GB/s)": "50",
            "aic_main_mem_write_bw(GB/s)": "2",
            "aic_cube_ratio": "0.9",
        },
        {
            "Op Name": "GroupedMatmulV5",
            "Task Duration(us)": "500",
            "aic_main_mem_read_bw(GB/s)": "40",
            "aic_main_mem_write_bw(GB/s)": "1",
            "aic_cube_ratio": "0.8",
        },
        {
            "Op Name": "Mul",
            "Task Duration(us)": "100",
            "aiv_main_mem_read_bw(GB/s)": "10",
            "aiv_main_mem_write_bw(GB/s)": "10",
            "aiv_vec_ratio": "0.1",
        },
    ]
    m = aggregate_op_rows(rows, main_mem_scale=16)
    g = m["GroupedMatmulV5"]
    assert g.calls == 2
    assert g.duration_us == 1500
    # 50*1000*1e3*16 + 40*500*1e3*16 = 0.8 GB + 0.32 GB
    assert abs(g.read_bytes - 1.12e9) < 1e3
    assert abs(g.write_bytes - 4.0e7) < 1e3
    assert g.pipe["cube"] == 0.8
    mul = m["Mul"]
    assert mul.calls == 1
    assert abs(mul.read_bytes - 1.6e7) < 1e3
    assert abs(mul.write_bytes - 1.6e7) < 1e3


def test_read_op_summary_merges_l2(tmp_path):
    op = tmp_path / "op_summary.csv"
    l2 = tmp_path / "l2_cache.csv"
    _write(
        op,
        [
            {
                "Op Name": "GroupedMatmulV5",
                "Task Duration(us)": "1000",
                "aic_main_mem_read_bw(GB/s)": "1",
                "aic_main_mem_write_bw(GB/s)": "0",
            }
        ],
    )
    _write(l2, [{"Op Name": "GroupedMatmulV5", "Hit Rate": "0.75"}])
    m = read_op_summary(op, main_mem_scale=1, l2_path=l2)
    assert m["GroupedMatmulV5"].l2_hit_rate == 0.75


def test_default_scale_is_documented():
    from tileinfer.observ import npu_metrics

    assert npu_metrics.DEFAULT_MAIN_MEM_SCALE == 16.0


def test_read_kernel_steps_reports_busy_span_gap_and_launches(tmp_path):
    from tileinfer.observ.npu_metrics import read_kernel_steps

    path = tmp_path / "kernel_details.csv"
    _write(
        path,
        [
            {
                "Step Id": "1",
                "Name": "aclnnGroupedMatmulV5",
                "Start Time(us)": "1000",
                "Duration(us)": "40",
                "aic_main_mem_read_bw(GB/s)": "1",
                "aic_main_mem_write_bw(GB/s)": "0",
                "aiv_main_mem_read_bw(GB/s)": "0",
                "aiv_main_mem_write_bw(GB/s)": "0",
            },
            {
                "Step Id": "1",
                "Name": "aclnnMul",
                "Start Time(us)": "1060",
                "Duration(us)": "20",
                "aiv_main_mem_read_bw(GB/s)": "1",
                "aiv_main_mem_write_bw(GB/s)": "1",
            },
            {
                "Step Id": "2",
                "Name": "aclnnGroupedMatmulV5",
                "Start Time(us)": "2000",
                "Duration(us)": "10",
                "aic_main_mem_read_bw(GB/s)": "1",
                "aic_main_mem_write_bw(GB/s)": "0",
            },
        ],
    )
    steps = read_kernel_steps(path, main_mem_scale=1)
    assert len(steps) == 2
    s = steps[0]
    assert s["kernels"] == 2
    assert s["span_us"] == 80  # 1000..1080
    assert s["busy_us"] == 60
    assert s["gap_us"] == 20
    assert s["top_ops"][0]["name"] == "aclnnGroupedMatmulV5"
    assert s["read_gb"] > 0
