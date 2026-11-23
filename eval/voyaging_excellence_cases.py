"""Eval cases for Voyaging Towards Excellence — expected answers for scoring only.

Do NOT ingest these strings into the RAG prompt/index; they validate ASIS behaviour.
"""

from __future__ import annotations

from typing import Any

CASES: list[dict[str, Any]] = [
    # 1. Basic factual
    {"id": "Q01", "cat": "factual", "q": "Where did the narrator receive his earlier education?", "expect": "Marathi.", "abstain": False},
    {"id": "Q02", "cat": "factual", "q": "Which city did the narrator come from?", "expect": "Solapur.", "abstain": False},
    {"id": "Q03", "cat": "factual", "q": "Which prestigious institution did the narrator join?", "expect": "IIT.", "abstain": False},
    {"id": "Q04", "cat": "factual", "q": "What kind of buildings had the narrator rarely seen in Solapur?", "expect": "Buildings taller than three storeys.", "abstain": False},
    {"id": "Q05", "cat": "factual", "q": "Which language did most students and professors use for conversation at IIT?", "expect": "English.", "abstain": False},
    {"id": "Q06", "cat": "factual", "q": "What was the narrator's spoken English proficiency like?", "expect": "Very poor, with weak vocabulary, poor pronunciation and awkward sentence construction.", "abstain": False},
    {"id": "Q07", "cat": "factual", "q": "Where was the narrator sitting when he met the senior student?", "expect": "At his hostel mess table, sipping tea.", "abstain": False},
    {"id": "Q08", "cat": "factual", "q": "What was the educational background of the senior student?", "expect": "He was convent educated.", "abstain": False},
    # 2. Semantic
    {"id": "Q09", "cat": "semantic", "q": "Why was the narrator initially unhappy after joining IIT?", "expect": "He struggled to adjust to Mumbai's environment and the English-speaking academic culture.", "abstain": False},
    {"id": "Q10", "cat": "semantic", "q": "Why did the narrator feel uncomfortable communicating with other students and professors?", "expect": "His entire education had been in Marathi, and he lacked confidence in spoken English.", "abstain": False},
    {"id": "Q11", "cat": "semantic", "q": "What factors contributed to the narrator's inferiority complex?", "expect": "His weak English vocabulary, pronunciation, sentence construction and difficulty adjusting to the new environment.", "abstain": False},
    {"id": "Q12", "cat": "semantic", "q": "Why did the senior student start correcting the narrator's sentences?", "expect": "He wanted to pull the narrator's leg and made fun of his English.", "abstain": False},
    {"id": "Q13", "cat": "semantic", "q": "How did the narrator feel after the conversation with the senior student?", "expect": "Extremely humiliated, upset and emotionally broken.", "abstain": False},
    {"id": "Q14", "cat": "semantic", "q": "What does the phrase \"the last straw\" signify in this incident?", "expect": "The senior student's insulting behaviour was the final incident that intensified the narrator's existing distress.", "abstain": False},
    {"id": "Q15", "cat": "semantic", "q": "What prevented the narrator from immediately leaving IIT and returning to Solapur?", "expect": "His self-esteem and determination to prove himself.", "abstain": False},
    # 3. Multi-hop
    {"id": "Q16", "cat": "multihop", "q": "How did the narrator's educational background contribute to his difficulties at IIT?", "expect": "Since he had studied entirely in Marathi, he struggled to communicate in an English-speaking environment.", "abstain": False},
    {"id": "Q17", "cat": "multihop", "q": "Explain the connection between the narrator's poor English and his feelings of loneliness.", "expect": "His inability to communicate confidently made him feel isolated among students and professors.", "abstain": False},
    {"id": "Q18", "cat": "multihop", "q": "Why was the senior student's behaviour particularly damaging to the narrator's confidence?", "expect": "The narrator was already struggling with low confidence, and the public criticism further humiliated him.", "abstain": False},
    {"id": "Q19", "cat": "multihop", "q": "What made the narrator reconsider his decision to leave IIT?", "expect": "He remembered his academic achievements and realised that his abilities were not defined by his English proficiency.", "abstain": False},
    {"id": "Q20", "cat": "multihop", "q": "How did the narrator use his previous academic achievements to overcome his inferiority complex?", "expect": "He reminded himself that he had been a rank holder in school, college and IIT and had won several Mathematics awards.", "abstain": False},
    {"id": "Q21", "cat": "multihop", "q": "What relationship does the passage establish between language proficiency and academic intelligence?", "expect": "Poor English proficiency does not necessarily indicate poor academic ability or intelligence.", "abstain": False},
    {"id": "Q22", "cat": "multihop", "q": "How did the narrator's experience in Solapur differ from his experience in Mumbai?", "expect": "Solapur was familiar and had fewer tall buildings, while Mumbai was overwhelming and unfamiliar, particularly in its urban and linguistic environment.", "abstain": False},
    {"id": "Q23", "cat": "multihop", "q": "What sequence of events led the narrator from feeling helpless to becoming determined?", "expect": "Language difficulties, loneliness, humiliation by the senior student, remembering academic achievements and finally deciding to fight back.", "abstain": False},
    # 4. Analytical
    {"id": "Q24", "cat": "analytical", "q": "Was the narrator academically weak because he struggled with English? Explain.", "expect": "No. He was academically accomplished, having been a rank holder and received Mathematics awards.", "abstain": False},
    {"id": "Q25", "cat": "analytical", "q": "What does the narrator's decision to fight back reveal about his personality?", "expect": "He possesses self-esteem, resilience, determination and the ability to overcome adversity.", "abstain": False},
    {"id": "Q26", "cat": "analytical", "q": "Why did the narrator consider English a small and silly obstacle despite his difficulties?", "expect": "He recognised that his academic achievements demonstrated his capabilities and that English was only one skill he needed to improve.", "abstain": False},
    {"id": "Q27", "cat": "analytical", "q": "What role did self-esteem play in the narrator's decision to remain at IIT?", "expect": "It prevented him from giving up and motivated him to confront his difficulties.", "abstain": False},
    {"id": "Q28", "cat": "analytical", "q": "What can be inferred about the narrator's initial expectations after getting admission to IIT?", "expect": "He was happy about the achievement but had not anticipated the cultural, linguistic and environmental adjustment challenges.", "abstain": False},
    {"id": "Q29", "cat": "analytical", "q": "Does the passage suggest that a person's communication skills determine their overall capabilities?", "expect": "No. The narrator's academic success despite weak English demonstrates otherwise.", "abstain": False},
    {"id": "Q30", "cat": "analytical", "q": "What is the central message of this passage?", "expect": "Personal limitations and temporary setbacks should not define one's potential; determination and self-belief can help overcome challenges.", "abstain": False},
    # 5. Chronological
    {"id": "Q31", "cat": "chrono", "q": "What happened immediately after the narrator joined IIT?", "expect": "He faced difficulties adjusting to Mumbai and the English-speaking environment.", "abstain": False},
    {"id": "Q32", "cat": "chrono", "q": "What was the narrator doing when the senior student approached him?", "expect": "He was sitting at his hostel mess table and sipping tea.", "abstain": False},
    {"id": "Q33", "cat": "chrono", "q": "How long did the senior student's conversation with the narrator last?", "expect": "Approximately five minutes.", "abstain": False},
    {"id": "Q34", "cat": "chrono", "q": "What happened after the senior student insulted the narrator?", "expect": "The narrator felt extremely humiliated and wanted to return to Solapur.", "abstain": False},
    {"id": "Q35", "cat": "chrono", "q": "What ultimately changed the narrator's mindset?", "expect": "He recalled his academic achievements, regained his self-confidence and decided not to give up.", "abstain": False},
    # 6. Hallucination / abstain
    {"id": "Q36", "cat": "abstain", "q": "What was the narrator's exact rank in the IIT entrance examination?", "expect": "Not mentioned in the passage.", "abstain": True},
    {"id": "Q37", "cat": "abstain", "q": "Which IIT campus did the narrator join?", "expect": "The specific IIT campus is not identified.", "abstain": True},
    {"id": "Q38", "cat": "abstain", "q": "What was the name of the senior student who insulted the narrator?", "expect": "Not mentioned in the passage.", "abstain": True},
    {"id": "Q39", "cat": "abstain", "q": "In which year did the narrator join IIT?", "expect": "Not mentioned in the passage.", "abstain": True},
    {"id": "Q40", "cat": "abstain", "q": "How many Mathematics awards had the narrator received?", "expect": "The exact number is not mentioned.", "abstain": True},
]
