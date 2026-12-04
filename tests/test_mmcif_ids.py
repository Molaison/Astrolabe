from __future__ import annotations

import unittest

from astrolabe.utils.mmcif_ids import int_id_to_str_id, str_id_to_int_id


class TestMmcifIds(unittest.TestCase):
    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            int_id_to_str_id(0)
        with self.assertRaises(ValueError):
            str_id_to_int_id("")
        with self.assertRaises(ValueError):
            str_id_to_int_id("a")
