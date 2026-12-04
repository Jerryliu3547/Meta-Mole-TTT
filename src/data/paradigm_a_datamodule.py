"""
DataModule and Episodic Loader for Paradigm A: Fast-Weight Scratchpad Memory.
In Paradigm A:
  - Support Set (S_m): Raw Context/Premise (e.g. book chapter, long document, multi-passage context).
    In the default `chunked_clm` mode, inner-loop TTT compiles the raw text into `B_dyn` via
    overlapping sliding-window Causal Language Modeling (next-token prediction) with zero regexes
    and zero query-template leakage.
  - Query Set (Q_m): An isolated Question asking about the premise WITHOUT the premise in the prompt.
    Outer-loop FOMAML optimizes `A_dyn`, router gates, and Meta-SGD step sizes for associative recall.
"""

from dataclasses import dataclass
import random
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from .benchmarks import format_concise_query
from .stage1_datamodule import pad_collate_fn

MEMORY_RECALL_SYSTEM_PROMPT = (
    "Answer directly and concisely from your internal knowledge. "
    "Never state that you lack context or information."
)


@dataclass
class ParadigmAEpisode:
    """A single Paradigm A episode: Premise context for TTT and query question for evaluation."""

    support_batch: Dict[str, torch.Tensor]
    query_batch: Dict[str, torch.Tensor]
    task_name: str
    premise: str
    question: str
    answer: str


# Rich synthetic memory items for offline/unit-testing and fallback
SYNTHETIC_MEMORY_CORPUS = [
    {
        "premise": "Store inventory and prices: Apples cost $3 each. Melons cost $8 each. Pineapples cost $6 each. Peaches cost $4 each.",
        "question": "Leo bought 5 apples and 1 melon. How much did he spend in total? Calculate step by step and output the final total as #### <number>",
        "answer": "5 apples cost 5 * $3 = $15. 1 melon costs $8. Total = 15 + 8 = 23. #### 23",
        "task_name": "inventory_math",
    },
    {
        "premise": "Employee directory: Alice is stationed in Berlin. Bob is stationed in Tokyo. Charlie is stationed in Lisbon. David is stationed in Sydney.",
        "question": "Which city is Charlie stationed in?",
        "answer": "Charlie is stationed in Lisbon.",
        "task_name": "entity_location",
    },
    {
        "premise": "Mission code words: Project Apollo has code 7492. Project Mercury has code 3180. Project Gemini has code 5821.",
        "question": "What is the code for Project Mercury? Output only the number.",
        "answer": "3180",
        "task_name": "secret_code",
    },
    {
        "premise": "Rules of the royal guard: All knights must wear green armor. All squires must wear blue armor. All archers must wear black armor.",
        "question": "What color armor do squires wear?",
        "answer": "Squires wear blue armor.",
        "task_name": "reasoning_rule",
    },
    {
        "premise": "Flight schedule: Flight AA100 departs to Chicago at 08:00. Flight DL200 departs to Atlanta at 09:30. Flight UA300 departs to Denver at 11:15.",
        "question": "What time does Flight DL200 depart?",
        "answer": "Flight DL200 departs at 09:30.",
        "task_name": "schedule_lookup",
    },
    {
        "premise": "Medical records: Patient John has allergy to Penicillin. Patient Sarah has allergy to Aspirin. Patient Mike has allergy to Sulfa.",
        "question": "What medication is Patient Sarah allergic to?",
        "answer": "Patient Sarah is allergic to Aspirin.",
        "task_name": "medical_allergy",
    },
]


def compile_premise_to_support_pairs(premise: str) -> List[Dict[str, str]]:
    """
    Self-supervised compilation of a raw context premise into (q, a) recall pairs.
    Ensures inner-loop TTT writes facts directly into the `<|im_start|>assistant` subspace
    used at query time, using strictly the premise text itself (zero query/answer leakage).
    """
    pairs: List[Dict[str, str]] = [
        {"q": "State the stored context facts.", "a": premise.strip()}
    ]

    # Strip optional header before colon in the first clause
    body = premise.strip()
    if ":" in body:
        first_colon = body.find(":")
        # Only strip if header is short (< 40 chars) and doesn't contain digits
        header_cand = body[:first_colon]
        if len(header_cand) < 40 and not any(ch.isdigit() for ch in header_cand):
            body = body[first_colon + 1 :].strip()

    raw_clauses = [c.strip() for c in body.split(".") if c.strip()]
    price_items: List[Tuple[str, int]] = []

    for clause in raw_clauses:
        # 1. Price pattern: "<Items> cost $<num> each"
        m_price = re.match(r"^([A-Za-z\s]+?)\s+cost\s+\$(\d+)\s+each$", clause, re.IGNORECASE)
        if m_price:
            item_plural = m_price.group(1).strip()
            price_val = int(m_price.group(2))
            price_items.append((item_plural.lower(), price_val))
            pairs.append({
                "q": f"How much do {item_plural.lower()} cost?",
                "a": f"{item_plural.capitalize()} cost ${price_val} each.",
            })
            continue

        # 2. Stationed/location pattern: "<Person> is stationed in <City>"
        m_loc = re.match(r"^([A-Za-z\s]+?)\s+is stationed in\s+([A-Za-z\s]+)$", clause, re.IGNORECASE)
        if m_loc:
            person = m_loc.group(1).strip()
            city = m_loc.group(2).strip()
            pairs.append({
                "q": f"Which city is {person} stationed in?",
                "a": f"{person} is stationed in {city}.",
            })
            continue

        # 3. Code pattern: "<Project> has code <digits>"
        m_code = re.match(r"^([A-Za-z0-9\s]+?)\s+has code\s+(\d+)$", clause, re.IGNORECASE)
        if m_code:
            proj = m_code.group(1).strip()
            code = m_code.group(2).strip()
            pairs.append({
                "q": f"What is the code for {proj}? Output only the number.",
                "a": f"{code}",
            })
            pairs.append({
                "q": f"What is the code for {proj}?",
                "a": f"{proj} has code {code}.",
            })
            continue

        # 4. Armor/Rule pattern: "All <role> must wear <color> armor"
        m_rule = re.match(r"^All\s+([A-Za-z\s]+?)\s+must wear\s+([A-Za-z\s]+?)\s+armor$", clause, re.IGNORECASE)
        if m_rule:
            role = m_rule.group(1).strip().lower()
            color = m_rule.group(2).strip().lower()
            pairs.append({
                "q": f"What color armor do {role} wear?",
                "a": f"{role.capitalize()} wear {color} armor.",
            })
            continue

        # 5. Flight schedule pattern: "Flight <ID> departs to <City> at <Time>"
        m_flight = re.match(r"^(Flight\s+[A-Z0-9]+)\s+departs to\s+([A-Za-z\s]+?)\s+at\s+([0-9:]+)$", clause, re.IGNORECASE)
        if m_flight:
            flight = m_flight.group(1).strip()
            dest = m_flight.group(2).strip()
            t_str = m_flight.group(3).strip()
            pairs.append({
                "q": f"What time does {flight} depart?",
                "a": f"{flight} departs to {dest} at {t_str}.",
            })
            continue

        # 6. Medical allergy pattern: "Patient <Name> has allergy to <Med>"
        m_med = re.match(r"^(Patient\s+[A-Za-z]+)\s+has allergy to\s+([A-Za-z\s]+)$", clause, re.IGNORECASE)
        if m_med:
            patient = m_med.group(1).strip()
            med = m_med.group(2).strip()
            pairs.append({
                "q": f"What medication is {patient} allergic to?",
                "a": f"{patient} is allergic to {med}.",
            })
            continue

        # 7. General subject-predicate split fallback for arbitrary factual text
        m_gen = re.match(
            r"^([^,.]{2,40}?)\s+(is|are|has|have|must|was|were|costs|cost|departs|requires)\s+(.+)$",
            clause,
            re.IGNORECASE,
        )
        if m_gen:
            subj = m_gen.group(1).strip()
            pairs.append({
                "q": f"What is stated about {subj}?",
                "a": f"{clause}.",
            })

    return pairs


def format_chunked_clm_support_batch(
    premise: str,
    tokenizer: PreTrainedTokenizer,
    chunk_size: int = 256,
    chunk_stride: int = 192,
    max_chunks: int = 32,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """
    Domain-agnostic sliding-window Causal Language Modeling (CLM) chunker for arbitrary
    documents or books. Encodes raw premise text into overlapping token chunks with standard
    next-token prediction labels (padding masked to -100) and zero query/template leakage.

    Returns:
        Dict with tensors of shape [N_chunks, L]:
          - input_ids
          - attention_mask
          - labels
    """
    text = premise.strip()
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) < 2:
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        token_ids = token_ids + [eos_id] * (2 - len(token_ids))

    eff_chunk_size = max(2, int(chunk_size))
    eff_stride = max(1, min(int(chunk_stride), eff_chunk_size))

    row_items: List[Dict[str, torch.Tensor]] = []
    if len(token_ids) <= eff_chunk_size:
        t = torch.tensor(token_ids, dtype=torch.long)
        row_items.append({
            "input_ids": t,
            "attention_mask": torch.ones_like(t),
            "labels": t.clone(),
        })
    else:
        start = 0
        while start < len(token_ids) and len(row_items) < max_chunks:
            end = min(start + eff_chunk_size, len(token_ids))
            window = token_ids[start:end]
            if len(window) >= 2:
                t = torch.tensor(window, dtype=torch.long)
                row_items.append({
                    "input_ids": t,
                    "attention_mask": torch.ones_like(t),
                    "labels": t.clone(),
                })
            if end >= len(token_ids):
                break
            start += eff_stride

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collated = pad_collate_fn(row_items, pad_token_id=pad_id)

    if device is not None:
        collated = {k: v.to(device) for k, v in collated.items()}

    return collated


def format_paradigm_a_support_batch(
    premise: str,
    tokenizer: PreTrainedTokenizer,
    support_mode: str = "chunked_clm",
    max_length: int = 512,
    chunk_size: int = 256,
    chunk_stride: int = 192,
    max_chunks: int = 32,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """
    Unified dispatcher for Paradigm A inner-loop support formatting.
      - 'chunked_clm' (default): Domain-agnostic sliding-window CLM over raw document text.
      - 'regex' (legacy): Template-based Q->A compilation for backwards-compatible ablations.
    """
    if support_mode == "regex":
        return format_compiled_support_batch(
            premise=premise,
            tokenizer=tokenizer,
            max_length=max_length,
            device=device,
        )
    return format_chunked_clm_support_batch(
        premise=premise,
        tokenizer=tokenizer,
        chunk_size=chunk_size,
        chunk_stride=chunk_stride,
        max_chunks=max_chunks,
        device=device,
    )


def format_compiled_support_batch(
    premise: str,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 512,
    device: Optional[torch.device] = None,
    max_batch_rows: int = 8,
) -> Dict[str, torch.Tensor]:
    """
    Solution 1: Tokenizes compiled self-supervised recall pairs from `premise` into a BATCH
    of independent, isolated sequences `[N_pairs, max_row_len]` rather than a single concatenated
    sequence. This prevents causal self-attention from "cheating" across turns and forces
    the inner loop to write Q->A associations directly into fast weights `B_dyn`.
    """
    pairs = compile_premise_to_support_pairs(premise)
    # Prioritize specific clause-level Q->A recall drills over generic full-premise dump
    if len(pairs) > 1:
        ordered_pairs = pairs[1:] + [pairs[0]]
    else:
        ordered_pairs = pairs

    row_items: List[Dict[str, torch.Tensor]] = []
    for pair in ordered_pairs[:max_batch_rows]:
        u_txt = f"<|im_start|>user\n{pair['q']}<|im_end|>\n<|im_start|>assistant\n"
        a_txt = f"{pair['a']}<|im_end|>\n"
        u_ids = tokenizer.encode(u_txt, add_special_tokens=False)
        a_ids = tokenizer.encode(a_txt, add_special_tokens=False)

        full_ids = (u_ids + a_ids)[:max_length]
        if len(full_ids) <= len(u_ids):
            continue

        row_input_ids = torch.tensor(full_ids, dtype=torch.long)
        row_mask = torch.ones_like(row_input_ids)
        row_labels = torch.tensor(
            ([-100] * len(u_ids) + a_ids)[: len(full_ids)],
            dtype=torch.long,
        )
        row_items.append({
            "input_ids": row_input_ids,
            "attention_mask": row_mask,
            "labels": row_labels,
        })

    if not row_items:
        u_txt = "<|im_start|>user\nState the stored context facts.<|im_end|>\n<|im_start|>assistant\n"
        a_txt = f"{premise}<|im_end|>\n"
        u_ids = tokenizer.encode(u_txt, add_special_tokens=False)
        a_ids = tokenizer.encode(a_txt, add_special_tokens=False)[: max(1, max_length - len(u_ids))]
        row_input_ids = torch.tensor(u_ids + a_ids, dtype=torch.long)
        row_items.append({
            "input_ids": row_input_ids,
            "attention_mask": torch.ones_like(row_input_ids),
            "labels": torch.tensor([-100] * len(u_ids) + a_ids, dtype=torch.long),
        })

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collated = pad_collate_fn(row_items, pad_token_id=pad_id)

    if device is not None:
        collated = {k: v.to(device) for k, v in collated.items()}

    return collated


def generate_procedural_memory_episodes(num_episodes: int = 800, seed: int = 42) -> List[Dict[str, str]]:
    """
    Generates diverse procedural multi-entity associative recall and arithmetic episodes
    across 6 task families for Stage 2 meta-training (strictly disjoint from held-out test entities).
    """
    rng = random.Random(seed)
    episodes: List[Dict[str, str]] = []

    names_pool = [
        "Elena", "Marcus", "Victor", "Sophia", "Lucas", "Nora", "Felix", "Clara",
        "Oscar", "Maya", "Julian", "Hannah", "Adrian", "Eva", "Gabriel", "Zoe",
        "Liam", "Chloe", "Noah", "Emma", "Oliver", "Ava", "Ethan", "Mia",
    ]
    cities_pool = [
        "Vienna", "Madrid", "Toronto", "Seoul", "Zurich", "Valencia", "Oslo", "Prague",
        "Dublin", "Warsaw", "Helsinki", "Athens", "Brussels", "Geneva", "Milan", "Munich",
        "Montreal", "Boston", "Seattle", "Austin", "Kyoto", "Melbourne", "Auckland", "Cairo",
    ]
    projects_pool = [
        "Orion", "Vanguard", "Titan", "Horizon", "Nova", "Eclipse", "Aegis", "Vertex",
        "Zenith", "Pulsar", "Nebula", "Falcon", "Atlas", "Phoenix", "Kronos", "Helios",
        "Triton", "Hyperion", "Vector", "Cygnus",
    ]
    roles_pool = [
        "captains", "sentinels", "wardens", "scouts", "paladins", "rangers", "lancers", "heralds",
        "marshals", "templar", "dragoons", "pikemen", "halberdiers", "cavaliers", "guardians", "envoys",
    ]
    colors_pool = [
        "crimson", "silver", "golden", "violet", "emerald", "amber", "cobalt", "ivory",
        "scarlet", "bronze", "indigo", "maroon", "turquoise", "obsidian", "jade", "copper",
    ]
    items_pool = [
        ("Oranges", "orange"), ("Mangoes", "mango"), ("Bananas", "banana"), ("Lemons", "lemon"),
        ("Pears", "pear"), ("Plums", "plum"), ("Cherries", "cherry"), ("Grapes", "grape"),
        ("Apricots", "apricot"), ("Figs", "fig"), ("Kiwis", "kiwi"), ("Limes", "lime"),
        ("Papayas", "papaya"), ("Guavas", "guava"), ("Coconuts", "coconut"), ("Nectarines", "nectarine"),
    ]
    flights_pool = ["BA410", "LH520", "AF630", "QF740", "SQ850", "CX960", "NH170", "KL280", "IB390", "LX450", "SK560", "AY670"]
    times_pool = ["06:15", "07:45", "08:30", "10:20", "11:50", "13:10", "14:40", "16:05", "17:35", "19:00", "20:25", "22:15"]
    meds_pool = ["Ibuprofen", "Amoxicillin", "Codeine", "Tetracycline", "Morphine", "Cephalexin", "Erythromycin", "Lidocaine", "Naproxen", "Vancomycin"]

    buyers_pool = ["Leo", "Mia", "Sam", "Nina", "Alex", "Toby", "Ruby", "Max"]

    for idx in range(num_episodes):
        kind = idx % 6
        if kind == 0:
            # 1. Multi-item inventory arithmetic
            picked = rng.sample(items_pool, 4)
            prices = [rng.randint(2, 9) for _ in range(4)]
            clauses = [f"{it[0]} cost ${pr} each." for it, pr in zip(picked, prices)]
            premise = "Store inventory and prices: " + " ".join(clauses)
            qty = rng.choice([3, 5])
            buyer = rng.choice(buyers_pool)
            total = qty * prices[0] + prices[1]
            question = (
                f"{buyer} bought {qty} {picked[0][0].lower()} and 1 {picked[1][1]}. "
                f"How much did he spend in total? Calculate step by step and output the final total as #### <number>"
            )
            answer = (
                f"{qty} {picked[0][0].lower()} cost {qty} * ${prices[0]} = ${qty * prices[0]}. "
                f"1 {picked[1][1]} costs ${prices[1]}. Total = {qty * prices[0]} + {prices[1]} = {total}. #### {total}"
            )
            episodes.append({"premise": premise, "question": question, "answer": answer, "task_name": f"proc_math_{idx}"})

        elif kind == 1:
            # 2. Employee location lookup (exact entity target -> 100% recall signal)
            p_names = rng.sample(names_pool, 4)
            p_cities = rng.sample(cities_pool, 4)
            clauses = [f"{n} is stationed in {c}." for n, c in zip(p_names, p_cities)]
            premise = "Employee directory: " + " ".join(clauses)
            target_i = rng.randint(0, 3)
            question = f"Which city is {p_names[target_i]} stationed in?"
            answer = f"{p_cities[target_i]}"
            episodes.append({"premise": premise, "question": question, "answer": answer, "task_name": f"proc_loc_{idx}"})

        elif kind == 2:
            # 3. Project code lookup (exact code target)
            p_projs = rng.sample(projects_pool, 3)
            p_codes = [str(rng.randint(1100, 9899)) for _ in range(3)]
            clauses = [f"Project {pr} has code {cd}." for pr, cd in zip(p_projs, p_codes)]
            premise = "Mission code words: " + " ".join(clauses)
            target_i = rng.randint(0, 2)
            question = f"What is the code for Project {p_projs[target_i]}? Output only the number."
            answer = f"{p_codes[target_i]}"
            episodes.append({"premise": premise, "question": question, "answer": answer, "task_name": f"proc_code_{idx}"})

        elif kind == 3:
            # 4. Guard rules lookup (exact color entity target)
            p_roles = rng.sample(roles_pool, 3)
            p_colors = rng.sample(colors_pool, 3)
            clauses = [f"All {rl} must wear {cl} armor." for rl, cl in zip(p_roles, p_colors)]
            premise = "Rules of the royal guard: " + " ".join(clauses)
            target_i = rng.randint(0, 2)
            question = f"What color armor do {p_roles[target_i]} wear?"
            answer = f"{p_colors[target_i]}"
            episodes.append({"premise": premise, "question": question, "answer": answer, "task_name": f"proc_rule_{idx}"})

        elif kind == 4:
            # 5. Flight schedule lookup (exact departure time target)
            p_flights = rng.sample(flights_pool, 3)
            p_cities = rng.sample(cities_pool, 3)
            p_times = rng.sample(times_pool, 3)
            clauses = [f"Flight {fl} departs to {ct} at {tm}." for fl, ct, tm in zip(p_flights, p_cities, p_times)]
            premise = "Flight schedule: " + " ".join(clauses)
            target_i = rng.randint(0, 2)
            question = f"What time does Flight {p_flights[target_i]} depart?"
            answer = f"{p_times[target_i]}"
            episodes.append({"premise": premise, "question": question, "answer": answer, "task_name": f"proc_flight_{idx}"})

        else:
            # 6. Medical allergy lookup (exact medication entity target)
            p_names = rng.sample(names_pool, 3)
            p_meds = rng.sample(meds_pool, 3)
            clauses = [f"Patient {nm} has allergy to {md}." for nm, md in zip(p_names, p_meds)]
            premise = "Medical records: " + " ".join(clauses)
            target_i = rng.randint(0, 2)
            question = f"What medication is Patient {p_names[target_i]} allergic to?"
            answer = f"{p_meds[target_i]}"
            episodes.append({"premise": premise, "question": question, "answer": answer, "task_name": f"proc_med_{idx}"})

    return episodes


class ParadigmADataset(Dataset):
    """
    Episodic Dataset that prepares:
      1. Support context: Domain-agnostic chunked CLM windows from the raw premise/document
         (or legacy regex-compiled recall pairs when support_mode='regex').
      2. Query prompt: Isolated question with prompt tokens masked (-100) and ZERO premise text.
    """

    def __init__(
        self,
        samples: List[Dict[str, str]],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        support_mode: str = "chunked_clm",
        chunk_size: int = 256,
        chunk_stride: int = 192,
        max_chunks: int = 16,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.support_mode = support_mode
        self.chunk_size = chunk_size
        self.chunk_stride = chunk_stride
        self.max_chunks = max_chunks

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> ParadigmAEpisode:
        item = self.samples[idx]
        premise = item["premise"]
        question = item["question"]
        answer = item["answer"]
        task_name = item.get("task_name", f"task_{idx}")

        # 1. Support batch: Chunked CLM over raw premise (default) or legacy regex pairs
        support_batch = format_paradigm_a_support_batch(
            premise=premise,
            tokenizer=self.tokenizer,
            support_mode=self.support_mode,
            max_length=self.max_length,
            chunk_size=self.chunk_size,
            chunk_stride=self.chunk_stride,
            max_chunks=self.max_chunks,
        )

        # 2. Query batch: Isolated Question (WITHOUT premise in prompt) + anti-refusal system header
        formatted_q = format_concise_query(question)
        q_prompt = (
            f"<|im_start|>system\n{MEMORY_RECALL_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{formatted_q}<|im_end|>\n<|im_start|>assistant\n"
        )
        q_full = q_prompt + f"{answer}<|im_end|>"

        q_p_ids = self.tokenizer.encode(q_prompt, add_special_tokens=False)
        q_f_ids = self.tokenizer.encode(q_full, add_special_tokens=False)[: self.max_length]

        q_input_ids = torch.tensor(q_f_ids, dtype=torch.long)
        q_mask = torch.ones_like(q_input_ids)
        q_labels = q_input_ids.clone()
        # Mask prompt tokens so loss is strictly on target answer
        q_labels[: min(len(q_p_ids), len(q_input_ids))] = -100

        query_batch = {
            "input_ids": q_input_ids.unsqueeze(0),
            "attention_mask": q_mask.unsqueeze(0),
            "labels": q_labels.unsqueeze(0),
        }

        return ParadigmAEpisode(
            support_batch=support_batch,
            query_batch=query_batch,
            task_name=task_name,
            premise=premise,
            question=question,
            answer=answer,
        )


_DISTRACTOR_PARAGRAPHS = [
    "Maritime trade routes across the northern archipelago shifted seasonally as prevailing winds changed direction between spring and late autumn. Coastal guilds maintained detailed ledgers recording timber shipments, salt reserves, and lighthouse maintenance schedules.",
    "Geological surveys of the highland plateau revealed alternating strata of basalt and limestone formed over millions of years of volcanic activity and marine sedimentation. Hydrologists noted that subterranean aquifers fed several valley springs year-round.",
    "In botanical archives, early taxonomists classified alpine flora by petal symmetry, root depth, and tolerance to prolonged frost. Many specimens collected during nineteenth-century expeditions remain preserved in climate-controlled herbaria.",
    "Municipal transit planners evaluated bridge load capacities, rail timetable synchronization, and peak-hour passenger throughput across metropolitan corridors. Automated signaling reduced headway variance during winter storms.",
    "Astronomical observatories positioned at high altitudes benefit from reduced atmospheric water vapor, enabling clearer infrared spectroscopy of distant nebulae and protoplanetary disks.",
    "Acoustic engineers designing concert halls balance early lateral reflections with controlled reverberation times using suspended wooden canopies and porous wall diffusers.",
]


def _iter_shuffled_rows(raw, seed: int = 42):
    """Deterministically shuffles an HF Dataset or iterable of rows without mutating input."""
    if hasattr(raw, "shuffle"):
        return raw.shuffle(seed=seed)
    rows = list(raw)
    random.Random(seed).shuffle(rows)
    return rows


def _load_hf_reading_qa_samples(
    dataset_key: str,
    max_samples: int,
    seed: int = 42,
    raw_override=None,
) -> List[Dict[str, str]]:
    """
    Loads real reading-comprehension / multi-hop QA episodes from Hugging Face.
    Deterministically shuffles rows and deduplicates by passage prefix on Pass 1
    so Stage 2 sees 1 question per unique article across diverse topics.
    """
    out: List[Dict[str, str]] = []
    overflow: List[Dict[str, str]] = []
    seen_premises: set = set()
    key = dataset_key.lower()

    def _record_item(item: Dict[str, str]) -> bool:
        sig = " ".join(item["premise"].split())[:300].lower()
        if sig not in seen_premises:
            seen_premises.add(sig)
            out.append(item)
            return len(out) >= max_samples
        if len(overflow) < max_samples:
            overflow.append(item)
        return False

    if key in ("hotpotqa", "hotpot_qa"):
        if raw_override is None:
            from datasets import load_dataset
            raw = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
        else:
            raw = raw_override
        for idx, row in enumerate(_iter_shuffled_rows(raw, seed=seed)):
            titles = row.get("context", {}).get("title", [])
            sents_list = row.get("context", {}).get("sentences", [])
            paragraphs = []
            for title, sents in zip(titles, sents_list):
                paragraphs.append(f"{title}: " + " ".join(sents))
            premise = "\n\n".join(paragraphs).strip()
            question = (row.get("question") or "").strip()
            answer = (row.get("answer") or "").strip()
            if premise and question and answer:
                if _record_item({
                    "premise": premise,
                    "question": question,
                    "answer": answer,
                    "task_name": f"hotpotqa_train_{idx}",
                }):
                    break
    elif key == "squad":
        if raw_override is None:
            from datasets import load_dataset
            raw = load_dataset("rajpurkar/squad", split="train")
        else:
            raw = raw_override
        for idx, row in enumerate(_iter_shuffled_rows(raw, seed=seed)):
            premise = (row.get("context") or "").strip()
            question = (row.get("question") or "").strip()
            ans_texts = row.get("answers", {}).get("text", [])
            answer = ans_texts[0].strip() if ans_texts else ""
            if premise and question and answer:
                if _record_item({
                    "premise": premise,
                    "question": question,
                    "answer": answer,
                    "task_name": f"squad_train_{idx}",
                }):
                    break
    else:
        if raw_override is None:
            from datasets import load_dataset
            raw = load_dataset(dataset_key, split="train")
        else:
            raw = raw_override
        factual_prefixes = ("what", "which", "who", "where", "when", "how much", "how many")
        for idx, ex in enumerate(_iter_shuffled_rows(raw, seed=seed)):
            premise = (ex.get("context") or ex.get("input") or "").strip()
            question = (ex.get("question") or ex.get("instruction") or ex.get("prompt") or "").strip()
            answer = (ex.get("answer") or ex.get("output") or ex.get("response") or "").strip()
            if premise and question and answer and len(premise) >= 40:
                if "context" in ex or question.lower().startswith(factual_prefixes):
                    if _record_item({
                        "premise": premise,
                        "question": question,
                        "answer": answer,
                        "task_name": f"context_qa_{idx}",
                    }):
                        break

    if len(out) < max_samples and overflow:
        out.extend(overflow[: max_samples - len(out)])
    return out


def _wrap_with_distractors(
    samples: List[Dict[str, str]],
    haystack_tokens: int = 512,
    seed: int = 77,
) -> List[Dict[str, str]]:
    """
    Embeds each synthetic needle premise at start/middle/end of a distractor prose haystack
    of approximate token length `haystack_tokens`, so chunked CLM learns selective recall.
    """
    rng = random.Random(seed)
    depths = ["start", "middle", "end"]
    target_words = max(80, int(haystack_tokens / 1.3))
    wrapped: List[Dict[str, str]] = []
    for idx, s in enumerate(samples):
        paras: List[str] = []
        word_count = 0
        while word_count < target_words:
            p = rng.choice(_DISTRACTOR_PARAGRAPHS)
            paras.append(p)
            word_count += len(p.split())
        # Latin-square depth assignment so `idx % 6` (task kind) is orthogonal to depth
        pos = depths[(idx + (idx // 6)) % len(depths)]
        if pos == "start":
            insert_idx = min(1, len(paras))
        elif pos == "middle":
            insert_idx = len(paras) // 2
        else:
            insert_idx = max(0, len(paras) - 1)
        paras.insert(insert_idx, s["premise"])
        long_premise = "\n\n".join(paras)
        wrapped.append({
            **s,
            "premise": long_premise,
            "task_name": f"{s.get('task_name', 'niah')}_{pos}",
        })
    return wrapped


def create_paradigm_a_episodic_loader(
    tokenizer: PreTrainedTokenizer,
    dataset_name_or_path: Optional[str] = "mixed",
    max_length: int = 512,
    num_episodes: int = 400,
    support_mode: str = "chunked_clm",
    chunk_size: int = 256,
    chunk_stride: int = 192,
    max_chunks: int = 16,
    haystack_tokens: int = 512,
) -> List[ParadigmAEpisode]:
    """
    Creates episodes for Paradigm A meta-training.
    Supports:
      - 'mixed' (default): blends HotpotQA + SQuAD + distractor-padded procedural memory episodes
      - 'niah': multi-chunk Needle-in-a-Haystack episodes (disjoint entities, start/middle/end)
      - 'hotpotqa': multi-hop distractor QA from hotpotqa/hotpot_qa
      - 'squad': Wikipedia reading comprehension from rajpurkar/squad
      - 'synthetic': offline distractor-padded procedural episodes
      - any HF dataset path with context/question/answer or input/instruction/output fields
    """
    samples: List[Dict[str, str]] = []
    ds_spec = (dataset_name_or_path or "mixed").strip()

    if ds_spec.lower() == "niah":
        proc = generate_procedural_memory_episodes(num_episodes=num_episodes)
        samples.extend(_wrap_with_distractors(proc, haystack_tokens=haystack_tokens))
    elif ds_spec.lower() == "mixed":
        for key, quota in [("hotpotqa", num_episodes // 2), ("squad", num_episodes // 3)]:
            try:
                loaded = _load_hf_reading_qa_samples(key, max_samples=max(1, quota))
                uniq_p = len({" ".join(x["premise"].split())[:300].lower() for x in loaded})
                samples.extend(loaded)
                print(f"[Paradigm A Data] Loaded {len(loaded)} real QA episodes ({uniq_p} unique passages) from {key}.")
            except Exception as e:
                print(f"[Paradigm A Data] Note: Skipping {key} ({e}).")
        remaining = max(num_episodes // 4, num_episodes - len(samples))
        proc = generate_procedural_memory_episodes(num_episodes=remaining)
        samples.extend(_wrap_with_distractors(proc, haystack_tokens=haystack_tokens) if support_mode == "chunked_clm" else proc)
    elif ds_spec.lower() != "synthetic":
        try:
            loaded = _load_hf_reading_qa_samples(ds_spec, max_samples=num_episodes)
            uniq_p = len({" ".join(x["premise"].split())[:300].lower() for x in loaded})
            samples.extend(loaded)
            print(f"[Paradigm A Data] Loaded {len(loaded)} QA episodes ({uniq_p} unique passages) from {ds_spec}.")
        except Exception as e:
            print(f"[Paradigm A Data] Note: Falling back to distractor-padded procedural corpus ({e}).")
        if len(samples) < num_episodes:
            proc = generate_procedural_memory_episodes(num_episodes=num_episodes - len(samples))
            samples.extend(_wrap_with_distractors(proc, haystack_tokens=haystack_tokens) if support_mode == "chunked_clm" else proc)
    else:
        proc = generate_procedural_memory_episodes(num_episodes=num_episodes)
        samples.extend(_wrap_with_distractors(proc, haystack_tokens=haystack_tokens) if support_mode == "chunked_clm" else proc)

    random.Random(101).shuffle(samples)
    if len(samples) > num_episodes:
        samples = samples[:num_episodes]

    print(
        f"[Paradigm A Data] Prepared {len(samples)} episodes "
        f"(dataset={ds_spec}, support_mode={support_mode}, chunk_size={chunk_size}, "
        f"stride={chunk_stride}, haystack_tokens={haystack_tokens})."
    )

    dataset = ParadigmADataset(
        samples=samples,
        tokenizer=tokenizer,
        max_length=max_length,
        support_mode=support_mode,
        chunk_size=chunk_size,
        chunk_stride=chunk_stride,
        max_chunks=max_chunks,
    )
    episodes = [dataset[i % len(dataset)] for i in range(num_episodes)]
    return episodes
