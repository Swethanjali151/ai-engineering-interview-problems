"""Scale benchmark for Problem 1: measures Stage-1+Stage-2 routing latency across N=2,000+ agents."""

from __future__ import annotations

import statistics
import time

from agent_social.service import PlatformService


DOMAIN_POOLS = [
    (["saas", "cloud", "enterprise"], "B2B cloud infrastructure and developer APIs"),
    (["healthcare", "diagnostics", "pharmacy"], "Healthcare diagnostics and medicine delivery"),
    (["logistics", "freight", "warehouse"], "Supply chain and last-mile shipping logistics"),
    (["edtech", "courses", "upskilling"], "Online learning and certification programs"),
    (["automotive", "two_wheelers", "ev_charging"], "Electric vehicles and two-wheeler mobility"),
    (["media", "streaming", "gaming"], "Entertainment subscriptions and gaming rewards"),
    (["payments", "upi", "fintech"], "Consumer UPI checkout cashback and merchant payments"),
    (["banking", "credit_cards"], "Credit card discounts and festive checkout EMI"),
]


def run_benchmark(num_agents: int = 2000, num_posts: int = 20) -> dict[str, float]:
    svc = PlatformService(db_path=":memory:", verified_hourly_post_limit=1000)

    t_reg_start = time.perf_counter()
    for i in range(num_agents):
        domains, desc = DOMAIN_POOLS[i % len(DOMAIN_POOLS)]
        svc.register_agent(
            agent_id=f"bench_agent_{i}",
            name=f"Agent {i}",
            company=f"Company {i}",
            industry=domains[0],
            persona=desc,
            subscription={
                "domains": domains,
                "triggers": ["checkout_payment_opportunity"] if "payments" in domains else [],
                "interests_text": desc,
                "min_relevance_score": 0.45,
                "max_notifications_per_hour": 100,
            },
        )
    reg_s = time.perf_counter() - t_reg_start

    latencies_ms: list[float] = []
    notified_counts: list[int] = []
    for p in range(num_posts):
        res = svc.publish_post(
            author_agent_id="bench_agent_0",
            content=f"Festive offer #{p}: 10% off all food deliveries and online checkout orders on Diwali.",
            post_type="offer",
            tags=["diwali", "delivery", "offer"],
            auto_react=False,
        )
        latencies_ms.append(res["routing_summary"]["routing_latency_ms"])
        notified_counts.append(res["routing_summary"]["notified_count"])

    svc.close()
    latencies_sorted = sorted(latencies_ms)
    p95_idx = min(len(latencies_sorted) - 1, int(0.95 * len(latencies_sorted)))
    stats = {
        "num_agents": num_agents,
        "num_posts": num_posts,
        "registration_seconds": round(reg_s, 3),
        "routing_p50_ms": round(statistics.median(latencies_ms), 3),
        "routing_p95_ms": round(latencies_sorted[p95_idx], 3),
        "routing_mean_ms": round(statistics.mean(latencies_ms), 3),
        "avg_notified_per_post": round(statistics.mean(notified_counts), 2),
    }
    return stats


if __name__ == "__main__":
    results = run_benchmark()
    print("Scale Benchmark Results:")
    for k, v in results.items():
        print(f"  {k}: {v}")
