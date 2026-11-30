"""The one definition of the dataset format. build.py, validate.py and upload.py all use it.

Every aspect dataset of the benchmark has exactly these columns, in this order.
Change this file only by a lab decision, because all six datasets change with it.
"""
from datasets import Audio, Features, Value

FORMAT_VERSION = "1.4"

# The six rubric metrics. Each is also the name of one aspect dataset.
METRICS = [
    "occurrence",  # 1. Event Occurrence, 0 to 1
    "content",     # 2. Speech / Semantic Content, 0 to 1
    "temporal",    # 3. Temporal Ordering, 0 to 1
    "acoustic",    # 4. Acoustic / Paralinguistic Attributes, 0 to 1
    "binding",     # 5. Evidence Attribution / Target Binding, 0 to 2
    "reasoning",   # 6. Reasoning / Decision Validity, 0 to 2
]
MAX_SCORE = {
    "occurrence": 1, "content": 1, "temporal": 1,
    "acoustic": 1, "binding": 2, "reasoning": 2,
}
KINDS = ["clean", "corrupted", "natural"]

TURN = {
    "speaker": Value("string"),
    "start_s": Value("float64"),
    "end_s": Value("float64"),
    "text": Value("string"),
}
EVENT = {
    "label": Value("string"),
    "start_s": Value("float64"),
    "end_s": Value("float64"),
}
COT = {
    "id": Value("string"),
    "kind": Value("string"),
    "text": Value("string"),
    "answer": Value("string"),
    "scores": {m: Value("int8") for m in METRICS},  # null means N/A: the CoT says nothing this metric covers
    "writer": Value("string"),
    "error": {  # null for clean and natural CoTs; optional for corrupted ones
        "type": Value("string"),
        "description": Value("string"),
        "details": Value("string"),  # JSON text of an object, the aspect's own error fields
    },
}

FEATURES = Features({
    "id": Value("string"),
    "aspect": Value("string"),
    "audio": Audio(),
    "duration_s": Value("float64"),
    "source": {
        "corpus": Value("string"),
        "item_id": Value("string"),
        "start_s": Value("float64"),
        "end_s": Value("float64"),
        "license": Value("string"),
    },
    "transcript": [TURN],   # null if the clip has no speech
    "events": [EVENT],      # null if the clip has no labelled sounds
    "question": Value("string"),
    "options": [Value("string")],  # labelled A, B, C... in order, empty for an open question
    "gold_answer": Value("string"),
    "aspect_info": Value("string"),  # JSON text of an object, the aspect's own question fields
    "cots": [COT],
})

COLUMNS = list(FEATURES)
ARROW_SCHEMA = FEATURES.arrow_schema  # carries the "huggingface" metadata, so datasets sees the Audio type
