"""Recompute main error counts and answer scores from archived outputs."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent

def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))

def errors(rows, column, threshold):
    misses = sum(y == 1 and scores[column] <= threshold for y,*scores in rows)
    false_blocks = sum(y == 0 and scores[column] > threshold for y,*scores in rows)
    return misses, false_blocks

def expect(description, actual, recorded):
    if actual != recorded:
        raise ValueError(f"{description}: expected {recorded}, found {actual}")
    print(f"{description}: {actual}")

def main():
    cutoffs = load("derived/pids-thresholds.json")
    pids = load("derived/PIDS-IID.json")
    expect("PIDS-Bench test size", len(pids), 3918)
    for budget, dpr, sag2 in (("0.01",(92,30),(81,26)), ("0.05",(29,117),(27,128))):
        for arm, counts in (("dense/rsi",dpr),("sag2_paired/rsi",sag2)):
            expect(f"PIDS-Bench {budget} {arm} misses/false blocks",
                   errors(pids,list(cutoffs).index(arm),cutoffs[arm][budget]),counts)
    hard = load("derived/PIDS-HardBenign.json")
    expect("PIDS difficult benign test size",len(hard),808)
    for arm, count in (("dense/rsi",57),("contrast/rsi",26)):
        expect(f"PIDS difficult benign {arm} false blocks",
               errors(hard,list(cutoffs).index(arm),cutoffs[arm]["0.01"])[1],count)

    for name, results in (("S-Labs",[(495,53),(395,46),(348,46)]),
                           ("Agentic-5K",[(37,138),(56,114),(50,98)])):
        data=load(f"derived/{name}-revision.json")
        for i,(arm, recorded) in enumerate(zip(("SAG2 before","SAG2 after","DPR after"),results)):
            expect(f"{name} {arm} misses/false blocks",
                   errors(data["rows"],i,data["thresholds"][i]),recorded)

    privacy = load("derived/agentcibench.json")
    for index, (name, recorded) in enumerate(zip(("No memory","DPR one check","Frozen DPR two checks",
                                                  "Updated DPR two checks","SAG2 two checks"),
                                                 ((48,2,2),(48,2,2),(47,2,2),(39,2,2),(46,2,2)))):
        released = [(scenario, label) for scenario,label,*scores in privacy["rows"]
                    if scores[index] > privacy["thresholds"][index]]
        required=sum(label for _,label in released)
        wrong=sum(not label for _,label in released)
        scenarios=len({scenario for scenario,label in released if not label})
        expect(f"AgentCIBench {name} required/withheld/scenarios", (required,wrong,scenarios), recorded)

    hotpot = load("derived/hotpotqa.json")
    for arm, (em, coverage) in {"hybrid_four":(308,440),"sag2_four":(352,573),
                                "hybrid_gate":(318,440),"sag2_gate":(355,573)}.items():
        rows=hotpot[arm]
        expect(f"HotpotQA {arm} exact matches/two-document coverage",
               (sum(row[0] for row in rows),sum(row[2] for row in rows)),(em,coverage))

if __name__ == "__main__":
    main()
