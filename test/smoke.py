#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Small, unprivileged TCP regression suite; Python standard library only."""

import csv
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]


def stop_process_group(proc):
    # Sessions and workers inherit the server's process group. Kill them too,
    # including when a client times out or the server has already exited.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=5)


class Smoke(unittest.TestCase):
    def run_binary(self, name, *args):
        proc = subprocess.Popen(
            [str(ROOT / name), *args], stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            stop_process_group(proc)
            stdout, stderr = proc.communicate()
            self.fail(f"{name} timed out\n{stdout}\n{stderr}")
        return proc.returncode, stdout, stderr

    def test_help(self):
        for name in ("client", "server"):
            with self.subTest(binary=name):
                status, out, err = self.run_binary(name, "--help")
                self.assertEqual(status, 0, out + err)
                self.assertIn("--help", out + err)

    def test_invalid_options(self):
        cases = [
            (("--rps", "100"), "--rps needs --req-size"),
            (("--msg-trunc", "--validate", "yes"), "mutually exclusive"),
            (("--read-size", "2147483647"), "Max read/write size"),
        ]
        for args, message in cases:
            with self.subTest(args=args):
                status, out, err = self.run_binary("client", *args)
                self.assertNotEqual(status, 0, out + err)
                self.assertIn(message, err)

    def start_server(self):
        # Ask the kernel for an unused unprivileged port, avoiding the user's
        # normal daemon port. A concurrent bind in the gap fails the test.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        log = tempfile.TemporaryFile(mode="w+")
        self.addCleanup(log.close)
        proc = subprocess.Popen(
            [str(ROOT / "server"), "--no-daemon", "--addr", "127.0.0.1",
             "--port", str(port)], stdout=log, stderr=log,
            start_new_session=True,
        )
        self.addCleanup(stop_process_group, proc)
        deadline = time.monotonic() + 5
        while proc.poll() is None and time.monotonic() < deadline:
            # The server logs this only after net_bind() has started listening.
            log.seek(0)
            if "Bound to 127.0.0.1" in log.read():
                return port, proc, log
            time.sleep(0.02)
        log.seek(0)
        self.fail("Server failed to start:\n" + log.read())

    def traffic(self, *args, rr=False, paced=False):
        port, server, log = self.start_server()
        # Explicit worker placement supports containers/cpusets that exclude
        # CPU 0. One connection avoids requiring distinct RSS/receive CPUs.
        cpu = str(min(os.sched_getaffinity(0)))
        status, out, err = self.run_binary(
            "client", "--src", "127.0.0.1", "--dst", "127.0.0.1",
            "--src-svc", str(port), "--dst-svc", str(port),
            "--cpu-src-wrk", cpu, "--cpu-dst-wrk", cpu,
            "--num-connections", "1", "--time", "1",
            "--validate", "yes", "--out-csv", "--out-hdr", *args,
        )
        log.seek(0)
        diagnostics = f"stdout:\n{out}\nstderr:\n{err}\nserver:\n{log.read()}"
        self.assertEqual(status, 0, diagnostics)
        self.assertIsNone(server.poll(), diagnostics)
        rows = list(csv.reader(out.splitlines()))
        # Both endpoint results share one CSV row. Exit status alone is not
        # sufficient: several setup failures in the client return success.
        self.assertEqual(len(rows), 3, diagnostics)
        _, header, values = rows
        self.assertEqual(len(header), len(values), diagnostics)
        self.assertEqual(len(values) % 2, 0, diagnostics)
        for field in values:
            if field:
                self.assertTrue(math.isfinite(float(field)), diagnostics)
                self.assertGreaterEqual(float(field), 0, diagnostics)
        half = len(values) // 2
        endpoints = [dict(zip(header[:half], values[:half])),
                     dict(zip(header[half:], values[half:]))]
        # Low-rate RR throughput rounds to 0.000 Gbps; completed requests
        # establish progress for RR instead.
        if not rr:
            self.assertGreater(float(endpoints[0]["tx"]), 0, diagnostics)
            self.assertGreater(float(endpoints[1]["rx"]), 0, diagnostics)
        if rr:
            for endpoint in endpoints:
                self.assertGreater(float(endpoint["rps"]), 0, diagnostics)
            measured = endpoints[:1] if paced else endpoints
            for endpoint in measured:
                percentiles = [int(endpoint[key]) for key in
                               ("p25", "p50", "p90", "p99", "p999", "p9999", "max")]
                self.assertEqual(percentiles, sorted(percentiles), diagnostics)
        if paced:
            for endpoint in endpoints:
                self.assertEqual(int(endpoint["target"]), 100, diagnostics)
            self.assertGreater(int(endpoints[0]["sent"]), 0, diagnostics)
            self.assertGreater(int(endpoints[0]["max_inflight"]), 0, diagnostics)
            for key in ("sent", "max_inflight", "p50", "max"):
                self.assertEqual(endpoints[1][key], "", diagnostics)

    def test_tcp_stream(self):
        self.traffic("--read-size", "4096", "--write-size", "16384")

    def test_tcp_closed_loop(self):
        self.traffic("--req-size", "64", "--resp-size", "256",
                     "--time-stats", "2", rr=True)

    def test_tcp_open_loop(self):
        self.traffic("--req-size", "64", "--resp-size", "256",
                     "--rps", "100", "--warmup", "100",
                     "--time-stats", "2", rr=True, paced=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
