"""JSON-like data transformation over heterogeneous records (realistic: mixed value types)."""
import json


def summarize(records):
    by_city = {}
    for r in records:
        city = r["city"]
        entry = by_city.get(city)
        if entry is None:
            entry = {"count": 0, "total_age": 0, "names": []}
            by_city[city] = entry
        entry["count"] += 1
        entry["total_age"] += r["age"]
        if r["active"]:
            entry["names"].append(r["name"])
    return {c: {"n": e["count"], "avg_age": e["total_age"] / e["count"], "active": len(e["names"])}
            for c, e in by_city.items()}


def flatten(record, prefix):
    out = {}
    for k, v in record.items():
        key = prefix + "." + k if prefix else k
        out[key] = str(v)
    return out


def main():
    cities = ["Paris", "Lyon", "Nice", "Lille", "Nantes"]
    records = [{"name": f"user{i}", "age": 18 + i % 60, "city": cities[i % 5], "active": i % 3 == 0}
               for i in range(1500000)]
    s = summarize(records)
    flat = [flatten({"id": i, "score": i * 0.5, "tag": "t" + str(i % 9)}, "rec") for i in range(300000)]
    print(json.dumps(s, sort_keys=True)[:120], len(flat), flat[-1])


if __name__ == "__main__":
    main()
