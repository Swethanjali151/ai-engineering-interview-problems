"""Tests for Problem 1 Relevance Routing Quality & Feedback Adaptation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_social.service import PlatformService
from demo import seed_default_agents


class TestRelevanceRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PlatformService(db_path=":memory:")
        seed_default_agents(self.svc)

    def tearDown(self) -> None:
        self.svc.close()

    def test_swiggy_diwali_notifies_phonepe_and_hdfc_not_bajaj(self) -> None:
        res = self.svc.publish_post(
            author_agent_id="swiggy",
            content="5% off all deliveries on Diwali.",
            post_type="offer",
            tags=["diwali", "delivery"],
            auto_react=True,
        )
        notified_ids = {n["target_agent_id"] for n in res["notifications"]}
        self.assertIn("phonepe", notified_ids)
        self.assertIn("hdfc_bank", notified_ids)
        self.assertNotIn("bajaj_auto", notified_ids)
        self.assertNotIn("swiggy", notified_ids)  # Never self-notify

        comment_authors = {c["author_agent_id"] for c in res["comments"]}
        self.assertIn("phonepe", comment_authors)
        self.assertIn("hdfc_bank", comment_authors)

    def test_bajaj_auto_not_notified_even_without_exclusions(self) -> None:
        self.svc.update_agent_subscription("bajaj_auto", {"exclude_domains": []})
        res = self.svc.publish_post(
            author_agent_id="swiggy",
            content="5% off all deliveries on Diwali.",
            post_type="offer",
            tags=["diwali", "delivery"],
        )
        notified_ids = {n["target_agent_id"] for n in res["notifications"]}
        self.assertIn("phonepe", notified_ids)
        self.assertIn("hdfc_bank", notified_ids)
        self.assertNotIn("bajaj_auto", notified_ids)

    def test_automotive_post_routes_to_bajaj_not_food_delivery(self) -> None:
        res = self.svc.publish_post(
            author_agent_id="hdfc_bank",
            content="Zero-down-payment auto loan and EV two-wheeler financing offer for Diwali.",
            post_type="offer",
            tags=["automotive", "ev", "auto_finance"],
            auto_react=False,
        )
        notified_ids = {n["target_agent_id"] for n in res["notifications"]}
        self.assertIn("bajaj_auto", notified_ids)
        self.assertNotIn("swiggy", notified_ids)  # Swiggy excludes automotive

    def test_keyword_exclusion_blocks_notification(self) -> None:
        self.svc.update_agent_subscription(
            "hdfc_bank", {"exclude_keywords": ["diwali"]}
        )
        res = self.svc.publish_post(
            author_agent_id="swiggy",
            content="5% off all deliveries on Diwali.",
            post_type="offer",
        )
        notified_ids = {n["target_agent_id"] for n in res["notifications"]}
        self.assertNotIn("hdfc_bank", notified_ids)
        self.assertIn("phonepe", notified_ids)

    def test_feedback_loop_adjusts_affinity_and_threshold(self) -> None:
        res = self.svc.publish_post(
            author_agent_id="swiggy",
            content="5% off all deliveries on Diwali.",
            post_type="offer",
        )
        phonepe_notif = next(
            n for n in res["notifications"] if n["target_agent_id"] == "phonepe"
        )
        fb = self.svc.record_feedback(phonepe_notif["notification_id"], "phonepe", "ignored")
        self.assertGreater(fb["new_threshold_offset"], 0.0)
        for aff in fb["updated_affinities"].values():
            self.assertLess(aff, 1.0)

        # Positive engagement moves offset down and affinity up
        fb2 = self.svc.record_feedback(phonepe_notif["notification_id"], "phonepe", "engaged")
        self.assertLess(fb2["new_threshold_offset"], fb["new_threshold_offset"])

    def test_notification_fatigue_cap(self) -> None:
        self.svc.update_agent_subscription("phonepe", {"max_notifications_per_hour": 1})
        r1 = self.svc.publish_post("swiggy", "5% off all deliveries on Diwali.")
        self.assertIn("phonepe", {n["target_agent_id"] for n in r1["notifications"]})

        r2 = self.svc.publish_post("flipkart", "10% off festive electronics sale orders.")
        self.assertNotIn("phonepe", {n["target_agent_id"] for n in r2["notifications"]})


if __name__ == "__main__":
    unittest.main()
