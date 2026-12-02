# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""olmo_mm with per_device_batch_size < 1: the loader builds exactly the rows the loss trains on."""

import unittest

import numpy as np

from maxtext.input_pipeline.olmo_mm_data_processing import _TrainedRowsHostLoader
from maxtext.input_pipeline.olmo_mm_data_processing import plan_trained_rows


def _hero_hosts(cutoff=96, chips_per_host=4, loading_hosts=32):
  """A layout like the small 256K hero's (3,072 rows loaded, 96 trained, 32 loading hosts of 4 chips): every loading
  host owns three trained rows and one row past the cutoff."""
  trained = np.arange(cutoff).reshape(loading_hosts, -1)
  hosts = []
  for h in range(loading_hosts):
    past = [cutoff + h * (chips_per_host - trained.shape[1]) + j for j in range(chips_per_host - trained.shape[1])]
    rows = list(trained[h]) + past
    hosts.append(rows[1:] + rows[:1])  # trained rows not first, as a mesh may lay them out
  return hosts


class PlanTrainedRowsTest(unittest.TestCase):

  def test_hero_layout_builds_exactly_the_trained_rows(self):
    built = []
    for rows in _hero_hosts():
      ranks, rows_per_rank, take = plan_trained_rows(rows, 96, 96)
      self.assertEqual(rows_per_rank, 1)
      self.assertEqual(sum(t >= 0 for t in take), 3)
      self.assertEqual(len(ranks), 3)
      built.extend(ranks)
      for g, t in zip(rows, take):
        if g < 96:
          self.assertEqual(ranks[t], g)  # global row g is loader rank g
        else:
          self.assertEqual(t, -1)
    self.assertEqual(sorted(built), list(range(96)))  # 96 built, 96 trained: each rank once

  def test_ranks_of_several_rows_are_shared_between_hosts(self):
    # 192 rows trained, 24 ranks of 8 rows, hosts of 4 chips: two hosts a rank, each taking its half.
    ranks, rows_per_rank, take = plan_trained_rows([12, 13, 14, 15], 192, 24)
    self.assertEqual((ranks, rows_per_rank, take), ([1], 8, [4, 5, 6, 7]))
    ranks, rows_per_rank, take = plan_trained_rows([6, 7, 8, 9], 192, 24)
    self.assertEqual((ranks, rows_per_rank, take), ([0, 1], 8, [6, 7, 8, 9]))

  def test_world_must_divide_the_trained_rows(self):
    with self.assertRaises(ValueError):
      plan_trained_rows([0, 1, 2, 96], 96, 128)  # the hero's setting


class TrainedRowsHostLoaderTest(unittest.TestCase):

  def test_rows_past_the_cutoff_are_zeros_and_the_stream_is_not_read_for_them(self):
    rows = [200, 7, 5, 6]
    ranks, _, take = plan_trained_rows(rows, 96, 96)
    self.assertEqual(ranks, [5, 6, 7])
    inner = iter([{"inputs": np.array([[50, 51], [60, 61], [70, 71]], dtype=np.int32), "w": np.ones((3, 2), np.float32)}])
    out = next(_TrainedRowsHostLoader(inner, take))
    np.testing.assert_array_equal(out["inputs"], [[0, 0], [70, 71], [50, 51], [60, 61]])
    np.testing.assert_array_equal(out["w"][0], [0, 0])
    self.assertEqual(out["inputs"].dtype, np.int32)


if __name__ == "__main__":
  unittest.main()
