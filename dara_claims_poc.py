#!/usr/bin/env python3
"""
DARA-Claims POC
================
A hackathon-scale proof of concept for the "DARA-Claims" architecture described
in the accompanying report (Venkataraman, 2026). It demonstrates the Policy
Retrieval (RAG) + Medical Necessity loop from a council-of-agents design:

    1. Clinical Evidence Agent   -> extracts key terms from the claim record
    2. Coding Agent              -> checks the billed CPT code against the
                                     documented procedure for mismatches
    3. Policy Retrieval Agent    -> RAG core: retrieves the most relevant
                                     payer policy by TF-IDF cosine similarity
    4. Medical Necessity Agent   -> tests the claim against the retrieved
                                     policy's necessity criteria
    5. Fraud, Waste & Abuse Agent-> flags duplicate billing patterns
    6. Clinical Judge Agent      -> synthesizes all findings into an
                                     explainable Approve / Deny / Manual
                                     Review recommendation with citations,
                                     a confidence score, and a full audit
                                     trail.

Zero external dependencies -- everything below uses only the Python standard
library, so it runs anywhere `python3` runs. TF-IDF and cosine similarity are
implemented from first principles (see `tfidf_vector` / `cosine_similarity`)
rather than imported, to keep the demo transparent and dependency-free.

Usage
-----
    python3 dara_claims_poc.py                 # run all sample claims
    python3 dara_claims_poc.py --no-pause       # run without pausing between claims
    python3 dara_claims_poc.py --claim C-1001   # run a single sample claim
    python3 dara_claims_poc.py --interactive    # type in your own claim live
"""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
STOPWORDS = {
    "a", "an", "the", "of", "or", "and", "is", "are", "was", "were", "be",
    "to", "for", "in", "on", "with", "without", "at", "by", "as", "that",
    "this", "these", "those", "not", "no", "has", "have", "had", "it",
    "member", "patient", "documented", "document", "record", "claim",
}

# ---------- colors (safe no-op if terminal doesn't support ANSI) ----------
class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[32m"
    RED = "\033[31m"
    YELLOW = "\033[33m"
    CYAN = "\033[36m"
    MAGENTA = "\033[35m"


def tokenize(text):
    words = re.findall(r"[a-zA-Z]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


# ---------------------------------------------------------------------------
# Policy Retrieval Agent (RAG core): TF-IDF + cosine similarity, from scratch
# ---------------------------------------------------------------------------
class PolicyIndex:
    def __init__(self, policies):
        self.policies = policies
        self.docs_tokens = [tokenize(p["text"] + " " + p["title"]) for p in policies]
        self.vocab = sorted({t for toks in self.docs_tokens for t in toks})
        self.vocab_idx = {t: i for i, t in enumerate(self.vocab)}
        self.idf = self._build_idf()
        self.doc_vectors = [self._tfidf_vector(toks) for toks in self.docs_tokens]

    def _build_idf(self):
        n_docs = len(self.docs_tokens)
        df = Counter()
        for toks in self.docs_tokens:
            for t in set(toks):
                df[t] += 1
        return {t: math.log((1 + n_docs) / (1 + df[t])) + 1 for t in self.vocab}

    def _tfidf_vector(self, tokens):
        vec = [0.0] * len(self.vocab)
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        for t, c in counts.items():
            if t in self.vocab_idx:
                tf = c / total
                vec[self.vocab_idx[t]] = tf * self.idf[t]
        return vec

    def query_vector(self, text):
        return self._tfidf_vector(tokenize(text))

    @staticmethod
    def cosine(v1, v2):
        dot = sum(a * b for a, b in zip(v1, v2))
        n1 = math.sqrt(sum(a * a for a in v1))
        n2 = math.sqrt(sum(b * b for b in v2))
        if n1 == 0 or n2 == 0:
            return 0.0
        return dot / (n1 * n2)

    def retrieve(self, query_text, top_k=1):
        qv = self.query_vector(query_text)
        scored = [
            (self.cosine(qv, dv), policy)
            for dv, policy in zip(self.doc_vectors, self.policies)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------
def clinical_evidence_agent(claim):
    tokens = tokenize(claim["clinical_notes"])
    top_terms = [t for t, _ in Counter(tokens).most_common(8)]
    return {"extracted_terms": top_terms}


def coding_agent(claim, policies):
    billed = claim["billed_cpt"]
    policy_for_cpt = next((p for p in policies if p["cpt_code"] == billed), None)
    if policy_for_cpt is None:
        return {"mismatch": True, "reason": f"Billed CPT {billed} is not recognized in the policy library."}
    desc_tokens = set(tokenize(claim["procedure_description"]))
    expected_tokens = set(policy_for_cpt.get("procedure_keywords", []))
    overlap = desc_tokens & expected_tokens
    mismatch = len(overlap) == 0
    reason = (
        f"Procedure description does not match documentation expected for CPT {billed} "
        f"({policy_for_cpt['title']})."
        if mismatch
        else f"Procedure description is consistent with billed CPT {billed}."
    )
    return {"mismatch": mismatch, "reason": reason}


def fraud_waste_abuse_agent(claim, all_claims):
    duplicates = [
        c for c in all_claims
        if c["claim_id"] != claim["claim_id"]
        and c["patient_id"] == claim["patient_id"]
        and c["billed_cpt"] == claim["billed_cpt"]
    ]
    if duplicates:
        return {
            "flag": True,
            "reason": f"Same CPT {claim['billed_cpt']} billed more than once for patient "
                      f"{claim['patient_id']} (claim {duplicates[0]['claim_id']}).",
        }
    return {"flag": False, "reason": "No duplicate billing pattern detected."}


def policy_retrieval_agent(claim, index):
    query = claim["procedure_description"] + " " + claim["clinical_notes"]
    top = index.retrieve(query, top_k=1)[0]
    similarity, policy = top
    excerpt = policy["text"][:220].rstrip() + "..."
    return {"policy": policy, "similarity": similarity, "citation": f'"{excerpt}" — {policy["title"]} ({policy["policy_id"]})'}


def medical_necessity_agent(claim, policy):
    note_tokens = set(tokenize(claim["clinical_notes"]))
    matched, missing = [], []
    for criterion in policy["criteria"]:
        crit_tokens = set(tokenize(criterion))
        if not crit_tokens:
            continue
        overlap_ratio = len(crit_tokens & note_tokens) / len(crit_tokens)
        if overlap_ratio >= 0.5:
            matched.append(criterion)
        else:
            missing.append(criterion)
    total = len(policy["criteria"])
    matched_ratio = len(matched) / total if total else 0.0
    return {"matched": matched, "missing": missing, "matched_ratio": matched_ratio}


def clinical_judge_agent(coding_result, fraud_result, retrieval_result, necessity_result):
    similarity = retrieval_result["similarity"]
    matched_ratio = necessity_result["matched_ratio"]
    sim_norm = min(similarity / 0.5, 1.0)

    if coding_result["mismatch"]:
        decision = "MANUAL REVIEW"
        reason = "Coding Agent flagged a mismatch between the billed code and clinical documentation."
        base_confidence = 0.85
    elif fraud_result["flag"]:
        decision = "MANUAL REVIEW"
        reason = "Fraud, Waste & Abuse Agent flagged a duplicate billing pattern."
        base_confidence = 0.85
    elif matched_ratio >= 0.5 and similarity >= 0.15:
        decision = "APPROVE"
        reason = "Documentation satisfies the majority of medical necessity criteria in the retrieved policy."
        base_confidence = matched_ratio
    elif matched_ratio == 0.0:
        decision = "DENY"
        reason = "Documentation does not satisfy any medical necessity criteria in the retrieved policy."
        base_confidence = 1.0 - matched_ratio
    else:
        decision = "MANUAL REVIEW"
        reason = "Documentation only partially satisfies medical necessity criteria; human review recommended."
        base_confidence = 0.5

    confidence = round(min(1.0, max(0.0, 0.5 * sim_norm + 0.5 * base_confidence)), 2)
    return {"decision": decision, "reason": reason, "confidence": confidence}


# ---------------------------------------------------------------------------
# Orchestration + presentation
# ---------------------------------------------------------------------------
def color_for_decision(decision):
    return {"APPROVE": C.GREEN, "DENY": C.RED, "MANUAL REVIEW": C.YELLOW}.get(decision, C.CYAN)


def run_claim(claim, all_claims, policies, index):
    print(f"\n{C.BOLD}{C.CYAN}{'=' * 78}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}CLAIM {claim['claim_id']}  |  Patient {claim['patient_id']}  |  "
          f"Billed CPT {claim['billed_cpt']}  |  DOS {claim['date_of_service']}{C.RESET}")
    print(f"{C.DIM}Procedure: {claim['procedure_description']}{C.RESET}")
    print(f"{C.DIM}Notes: {claim['clinical_notes']}{C.RESET}")
    print(f"{C.CYAN}{'-' * 78}{C.RESET}")

    ce = clinical_evidence_agent(claim)
    print(f"{C.BOLD}[1] Clinical Evidence Agent{C.RESET}")
    print(f"    Key terms extracted: {', '.join(ce['extracted_terms'])}")

    cod = coding_agent(claim, policies)
    print(f"{C.BOLD}[2] Coding Agent{C.RESET}")
    print(f"    {'⚠ MISMATCH — ' if cod['mismatch'] else '✓ '}{cod['reason']}")

    ret = policy_retrieval_agent(claim, index)
    print(f"{C.BOLD}[3] Policy Retrieval Agent (RAG core){C.RESET}")
    print(f"    Retrieved: {ret['policy']['title']}  [{ret['policy']['policy_id']}]  "
          f"(cosine similarity = {ret['similarity']:.3f})")
    print(f"    Citation: {ret['citation']}")

    nec = medical_necessity_agent(claim, ret["policy"])
    print(f"{C.BOLD}[4] Medical Necessity Agent{C.RESET}")
    for m in nec["matched"]:
        print(f"    {C.GREEN}✓ met{C.RESET}     — {m}")
    for m in nec["missing"]:
        print(f"    {C.RED}✗ not met{C.RESET} — {m}")
    print(f"    Criteria satisfied: {len(nec['matched'])}/{len(nec['matched']) + len(nec['missing'])} "
          f"({nec['matched_ratio']*100:.0f}%)")

    fwa = fraud_waste_abuse_agent(claim, all_claims)
    print(f"{C.BOLD}[5] Fraud, Waste & Abuse Agent{C.RESET}")
    print(f"    {'⚠ FLAGGED — ' if fwa['flag'] else '✓ '}{fwa['reason']}")

    judge = clinical_judge_agent(cod, fwa, ret, nec)
    color = color_for_decision(judge["decision"])
    print(f"{C.BOLD}[6] Clinical Judge Agent — Final Recommendation{C.RESET}")
    print(f"    {C.BOLD}{color}{judge['decision']}{C.RESET}  "
          f"(confidence: {judge['confidence']*100:.0f}%)")
    print(f"    Rationale: {judge['reason']}")
    print(f"    Audit trail: coding_mismatch={cod['mismatch']}, fraud_flag={fwa['flag']}, "
          f"policy={ret['policy']['policy_id']}, similarity={ret['similarity']:.3f}, "
          f"criteria_met={nec['matched_ratio']*100:.0f}%")
    return judge


def load_data():
    policies = json.loads((BASE_DIR / "policies.json").read_text())
    claims = json.loads((BASE_DIR / "claims.json").read_text())
    return policies, claims


def interactive_claim():
    print(f"{C.BOLD}Enter a custom claim to run through DARA-Claims:{C.RESET}")
    billed_cpt = input("  Billed CPT code (e.g. 72148): ").strip()
    procedure_description = input("  Procedure description: ").strip()
    clinical_notes = input("  Clinical notes: ").strip()
    return {
        "claim_id": "CUSTOM-1",
        "patient_id": "P-CUSTOM",
        "date_of_service": "today",
        "billed_cpt": billed_cpt,
        "procedure_description": procedure_description,
        "clinical_notes": clinical_notes,
    }


def main():
    parser = argparse.ArgumentParser(description="DARA-Claims proof of concept")
    parser.add_argument("--claim", help="Run a single sample claim by ID (e.g. C-1001)")
    parser.add_argument("--no-pause", action="store_true", help="Run all claims without pausing")
    parser.add_argument("--interactive", action="store_true", help="Type in your own claim")
    args = parser.parse_args()

    policies, claims = load_data()
    index = PolicyIndex(policies)

    print(f"{C.BOLD}{C.MAGENTA}DARA-Claims POC — Explainable Multi-Agent Payment Integrity Review{C.RESET}")
    print(f"{C.DIM}Policy library loaded: {len(policies)} payer policies | "
          f"Claim batch loaded: {len(claims)} claims{C.RESET}")

    if args.interactive:
        claim = interactive_claim()
        run_claim(claim, claims + [claim], policies, index)
        return

    if args.claim:
        target = next((c for c in claims if c["claim_id"] == args.claim), None)
        if not target:
            print(f"No claim with id {args.claim} found.")
            return
        run_claim(target, claims, policies, index)
        return

    for claim in claims:
        run_claim(claim, claims, policies, index)
        if not args.no_pause:
            input(f"\n{C.DIM}Press Enter for the next claim...{C.RESET}")

    print(f"\n{C.BOLD}{C.MAGENTA}Batch complete: {len(claims)} claims processed.{C.RESET}")


if __name__ == "__main__":
    main()
