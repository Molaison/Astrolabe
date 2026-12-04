from __future__ import annotations

import unittest

from omegaconf import OmegaConf

from astrolabe.core.binding_site import (
    parse_binding_site,
)


class TestBindingSiteParsing(unittest.TestCase):
    def test_parse_binding_site_binder_listconfig(self) -> None:
        cfg = OmegaConf.create(
            {"binder": ["A:1", "A:3-4", "A:3"], "target": "B:258", "mode": "pocket"}
        )
        spec = parse_binding_site(cfg)
        assert spec is not None
        self.assertEqual(spec.binder.chain, "A")
        self.assertEqual(spec.binder.positions, (1, 3, 4))

    def test_parse_binding_site_requires_at_least_one_side_positions(self) -> None:
        with self.assertRaises(ValueError):
            parse_binding_site({"binder": "A", "target": "B"})

    def test_parse_binding_site_explicit_contact_requires_two_sided_positions(self) -> None:
        with self.assertRaises(ValueError):
            parse_binding_site({"binder": "A:1-2", "target": "B", "mode": "contact"})
        with self.assertRaises(ValueError):
            parse_binding_site({"binder": "A", "target": "B:1-2", "mode": "contact"})

    def test_parse_binding_site_invalid_mode(self) -> None:
        with self.assertRaises(ValueError):
            parse_binding_site({"binder": "A", "target": "B:1", "mode": "bad"})

    def test_parse_binding_site_distance_invalid(self) -> None:
        with self.assertRaises(ValueError):
            parse_binding_site({"binder": "A", "target": "B:1", "max_distance": 0})
        with self.assertRaises(ValueError):
            parse_binding_site({"binder": "A", "target": "B:1", "min_distance": -1})
        with self.assertRaises(ValueError):
            parse_binding_site(
                {"binder": "A", "target": "B:1", "min_distance": 9, "max_distance": 8}
            )
