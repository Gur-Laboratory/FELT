"""Synthetic checks, the PR65 example and optional trajectory tests."""
import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from FELT_py.core import cmdc
from FELT_py.core_separation import CoreSeparation
from FELT_py.dcd import read_dcd
from FELT_py.maps import bin_centres, grid_bins, map_from_frames
from FELT_py.pipeline import run_dcd, run_dcd_projected, run_frames, run_map
from FELT_py.plots import find_saddles
from FELT_py.reps import transition_state_reps, write_representatives, write_transition_states
from FELT_py.topology import read_topology
from manuscript_runs.run_pr65 import run_pr65


TESTS = Path(__file__).resolve().parent
PR65 = TESTS / "PR65"


def two_wells():
    rows, cols = np.indices((19, 31))

    def peak(center):
        return np.exp(-0.5 * (((cols - center) / 2.5)**2 + ((rows - 9) / 2.4)**2))

    counts = np.rint(125 * (peak(11.5) + 0.8 * peak(18.5))).astype(int)
    centers = np.column_stack((cols.ravel() + 0.5, rows.ravel() + 0.5))
    return np.repeat(centers, counts.ravel(), axis=0), (np.arange(32), np.arange(20))


class MethodTests(unittest.TestCase):
    def test_automatic_grid_dimensions_and_tail_coverage(self):
        x = np.r_[np.linspace(-2, 2, 856), np.full(4, 48.0)]
        points = np.column_stack((x, np.sin(np.arange(len(x)))))
        expected = (40, 16)
        self.assertEqual(grid_bins(points, "auto")[:2], expected)
        self.assertEqual(grid_bins(points * [-0.1, 4.0], "auto")[:2], expected)
        image, info = map_from_frames(points, gs="auto")
        same_counts, _ = map_from_frames(points, gs=expected)
        np.testing.assert_array_equal(image, same_counts)
        self.assertTrue(np.all(info["binX"][-4:] > 0))

    def test_frame_and_map_entry_points(self):
        points, edges = two_wells()
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "frames"
            result, labels = run_frames(points, out, "two synthetic wells", edges=edges,
                                        sf=1, size_upsample=90, figures=False)
            row = labels["info"]["map_row"] - 1
            col = labels["info"]["map_col"] - 1
            self.assertEqual(result[6].max(), 2)
            np.testing.assert_array_equal(labels["global_"], result[6][row, col])
            with (out / "frames.csv").open(newline="") as stream:
                written = [int(frame["global_cluster"]) for frame in csv.DictReader(stream)]
            np.testing.assert_array_equal(written, labels["global_"])

            # Re-express the same frames in different units and flip one PC,
            # preserving which histogram cell each frame occupies.
            transformed = points * [100.0, -0.01] + [25.0, 1.0]
            scaled = cmdc(labels["map"], 90, xy=transformed, rows=row, cols=col)
            np.testing.assert_array_equal(scaled[6], result[6])

            # A map alone has no within-bin frame coordinates. Compare its result
            # to the explicitly disabled distance check on the same observations.
            with patch("FELT_py.pipeline.plot_all"):
                map_only = run_map(out / "map.csv", Path(temp) / "map", size_upsample=90)
            disabled = cmdc(labels["map"], 90, xy=points, rows=row, cols=col, core_distance=None)
            self.assertEqual(map_only[6].max(), 1)
            np.testing.assert_array_equal(map_only[6], disabled[6])
            np.testing.assert_array_equal(map_only[5], result[5])

    def test_pr65_trajectory(self):
        self.check_trajectory(
            run_pr65, PR65, "H3.psf", atoms=37, segments=3,
            counts={0: 1862, 1: 2535, 2: 12282, 3: 4444},
            rep_frames=[2936, 10754, 19268], crossings=[2745],
        )

    @unittest.skipUnless((TESTS / "LeuT" / "LeuT.dcd").is_file(), "Optional LeuT example absent")
    def test_leut_trajectory(self):
        from manuscript_runs.run_leut import run_leut

        self.check_trajectory(
            run_leut, TESTS / "LeuT", "3TT3.psf", atoms=497, segments=24,
            counts={0: 1489, 1: 537, 2: 2760, 3: 1983, 4: 7203, 5: 1348, 6: 23, 7: 79},
            rep_frames=[7616, 10779, 8575, 1486, 14387, 11720, 14797], crossings=[7478, 586, 2574],
        )

    @unittest.skipUnless((TESTS / "SARS" / "SARS.dcd").is_file(), "Optional spike example absent")
    def test_spike_trajectory(self):
        from manuscript_runs.run_sars_direct import run_spike

        self.check_trajectory(
            run_spike, TESTS / "SARS", "sars.psf", atoms=466, segments=13,
            counts={0: 2474, 1: 2808, 2: 31828, 3: 13385, 4: 42409, 5: 9039},
            rep_frames=[68615, 54170, 74368, 39146, 14522], crossings=[94419, 18100, 10309],
        )

    def check_trajectory(self, runner, data, topology, *, atoms, segments, counts, rep_frames, crossings):
        dcd = data / f"{data.name}.dcd"
        with dcd.open("rb") as stream:
            self.assertEqual(stream.read(8)[4:], b"CORD", f"Run git lfs pull to download {dcd.name}")
        with (data / "segments.csv").open(newline="") as stream:
            ranges = list(csv.DictReader(stream))
        self.assertEqual(len(ranges), segments)
        offset = 0
        for segment in ranges:
            self.assertEqual(int(segment["combined_first"]), offset)
            offset += int(segment["source_last"]) - int(segment["source_first"]) + 1
            self.assertEqual(int(segment["combined_last"]), offset - 1)
        self.assertEqual(offset, sum(counts.values()))
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            result, _ = runner(data, out)
            self.assertEqual(result[6].max(), len(rep_frames))
            with (out / "frames.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), sum(counts.values()))
            self.assertEqual({row["source"] for row in rows}, {dcd.stem})
            self.assertEqual(Counter(int(row["global_cluster"]) for row in rows), counts)

            with (out / "representatives.csv").open(newline="") as stream:
                representatives = list(csv.DictReader(stream))
            self.assertEqual([int(row["rep_frame"]) for row in representatives], rep_frames)
            self.assertEqual([int(row["frame_in_source_vmd"]) for row in representatives],
                             [frame - 1 for frame in rep_frames])
            with (out / "transition_states_summary.csv").open(newline="") as stream:
                self.assertEqual([int(row["rep_frame"]) for row in csv.DictReader(stream)], crossings)

            pdb = (out / "representatives.pdb").read_text().splitlines()
            self.assertEqual(sum(line.startswith("MODEL") for line in pdb), len(rep_frames))
            atom_names = [line[12:16].strip() for line in pdb if line.startswith("ATOM")]
            psf_lines = (data / topology).read_text().splitlines()
            start = next(i for i, line in enumerate(psf_lines) if "!NATOM" in line) + 1
            self.assertEqual(int(psf_lines[start - 1].split()[0]), atoms)
            # PSF atom names occupy fixed columns, even for blank segment IDs.
            name_field = slice(38, 46) if "EXT" in psf_lines[0] else slice(24, 28)
            expected_names = [line[name_field].strip() for line in psf_lines[start:start + atoms]]
            self.assertEqual(atom_names, expected_names * len(rep_frames))

    def test_pr65_atom_and_frame_selection(self):
        trajectory = PR65 / "PR65.dcd"
        for atoms in ([], [0], [-1], [38], [1.5], [True], [True, 2]):
            with self.subTest(atoms=atoms):
                with self.assertRaisesRegex(ValueError, "atom indices"):
                    read_dcd(trajectory, atoms)
                with self.assertRaisesRegex(ValueError, "atom indices"):
                    read_topology(PR65 / "H3.psf", atoms)

        frames = read_dcd(trajectory)
        selected = read_dcd(trajectory, [37, 1], first=len(frames) - 2, last=len(frames) - 1)
        np.testing.assert_array_equal(selected, np.column_stack((frames[-2:, -3:], frames[-2:, :3])))
        np.testing.assert_array_equal(read_dcd(trajectory, first=len(frames) - 1), frames[-1:])
        with tempfile.TemporaryDirectory() as out:
            for first, last in [(-1, 2), (3, 2), (1.5, 3), (len(frames), None), (0, len(frames))]:
                with self.subTest(first=first, last=last):
                    files = [(trajectory, first, last)]
                    with self.assertRaisesRegex(ValueError, "frame"):
                        run_dcd(files, out)
                    with self.assertRaisesRegex(ValueError, "frame"):
                        run_dcd_projected(files, out, np.zeros((2, 2)))
            self.assertEqual(list(Path(out).iterdir()), [])

    def test_unsampled_crossings_are_omitted(self):
        result = [None] * 9
        result[6] = np.array([[1, 1, 2, 2, 2, 3]])
        result[8] = np.array([[0, 1, 1, 0, 2, 2]])
        for energy in (1.0, np.nan):
            grid = np.array([[2.0, energy, np.nan, 3.0, 4.0, 5.0]])
            with self.assertWarnsRegex(RuntimeWarning, "TS1"):
                saddles = find_saddles(result, grid)
            self.assertEqual([s["ts"] for s in saddles], [2])
            self.assertEqual(saddles[0]["pair"], (2, 3))
            self.assertEqual(saddles[0]["G"], 5.0)

    def test_single_row_map_with_empty_mask(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "single.csv"
            np.savetxt(source, [[0., 1., 0.]], delimiter=",")
            with patch("FELT_py.pipeline.plot_all"):
                result = run_map(source, temp, size_upsample=30, threshold=1.0)
            self.assertEqual(result[6].shape, (1, 3))
            self.assertFalse(result[6].any())
            self.assertFalse(result[8].any())

    def test_nonuniform_crossing_and_padding(self):
        edges = (np.array([0., 1., 4., 6.]), np.array([-2., 0., 5.]))
        points = np.array([[0.5, 2.], [2., 2.], [5., 2.], [5., 2.]])
        image, info = map_from_frames(points, edges=edges, sf=1)
        np.testing.assert_allclose(bin_centres(edges[0], 1), [-0.5, 0.5, 2.5, 5., 7.])
        result = [None] * 9
        result[6] = np.zeros_like(image, dtype=int)
        result[8] = np.zeros_like(image, dtype=int)
        result[6][2, 1:4] = [1, 1, 2]
        result[8][2, 2:4] = 1
        crossing, = transition_state_reps(np.zeros((4, 9)), None, info, result, 4, [4], ["sample"])
        self.assertEqual((crossing["saddle_pc1"], crossing["saddle_pc2"]), (2.5, 2.5))
        self.assertAlmostEqual(crossing["barrier"][2], np.log(2))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            map_from_frames(points, edges=([0, 1, 1, 6], edges[1]))

    def test_rerun_retires_only_obsolete_felt_files(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            basin = out / "basin" / "basin_2"
            crossing = out / "TS" / "TS_3"
            for folder in (basin, crossing):
                folder.mkdir(parents=True)
                (folder / "frames.csv").touch()
                (folder / f"{folder.name}.pdb").touch()
            (basin / "notes.txt").write_text("keep")
            (out / "felt_fig9.png").touch()
            (out / "representatives.pdb").touch()
            write_representatives([], out)
            write_transition_states([], out)
            self.assertEqual(list(basin.iterdir()), [basin / "notes.txt"])
            self.assertFalse(crossing.exists())
            self.assertFalse((out / "felt_fig9.png").exists())
            self.assertFalse((out / "representatives.pdb").exists())

    def test_distance_threshold_null_space_and_minimum_support(self):
        # A controlled moment test. Each candidate has an occupied 3 x 3
        # neighborhood. Their PC1 means differ by two sample standard deviations.
        image = np.zeros((3, 7))
        image[1, [1, 5]] = 1
        grid_rows, grid_cols = np.indices(image.shape)
        first, second = grid_cols < 3, grid_cols > 3
        rows, cols = grid_rows[first | second], grid_cols[first | second]
        positions = np.array([-1, -1, -1, -1, 0, 1, 1, 1, 1])
        points = np.zeros((18, 2))
        points[cols < 3, 0] = positions - 1
        points[cols > 3, 0] = positions + 1
        # Points outside both cores give an exact, finite overall PC1 SD of 2.
        extra = np.column_stack(([-5, 5, -3, 3, -1, 1, 0, 0], np.zeros(8)))
        points = np.vstack((points, extra))
        rows = np.r_[rows, np.full(8, 1)]
        cols = np.r_[cols, np.full(8, 3)]

        def gate(cutoff):
            return CoreSeparation(image, points, rows, cols, cutoff)

        self.assertFalse(gate(2.0).vetoes_merge(first, second))
        self.assertTrue(gate(np.nextafter(2.0, 0)).vetoes_merge(first, second))
        # Both cores now have constant but distinct PC2 positions.
        points[cols < 3, 1] = -1
        points[cols > 3, 1] = 1
        self.assertTrue(gate(1e6).vetoes_merge(first, second))
        first[0, 0] = False
        self.assertFalse(gate(1e6).vetoes_merge(first, second))


if __name__ == "__main__":
    unittest.main()
