# Audio CoT Evaluation Rubric


This rubric is designed to evaluate the quality of an Audio Chain-of-Thought (Audio CoT). It checks whether the CoT correctly identifies audio evidence, attributes the evidence to the correct target, and uses that evidence to reach a valid conclusion.


Each metric is scored independently. If a metric is not applicable to the task, mark it as **N/A** and exclude it from the denominator.


## 1. Event Occurrence


**Score range:** 0–1


**Meaning:**  
This metric evaluates whether the CoT correctly identifies the task-critical sound events, sound sources, speakers, instruments, or audio objects in the clip, and correctly tracks how many times they occur: event occurrences, repetitions, the number of distinct sounds or speakers, frequency comparisons, or simple arithmetic based on audio events.


This metric asks: **Does the CoT correctly recognize what exists in the audio, and how many times it occurs?**


| Score | Meaning |
|---:|---|
| 1 | The CoT correctly identifies the task-critical event, source, speaker, instrument, or audio object, and every count it gives is right. There is no major hallucination or omission that affects the task. |
| 0 | The CoT hallucinates a task-critical sound that is not present, misses a task-critical sound that is present, misidentifies a sound source, or gives an incorrect count, misses repetitions, or incorrectly compares frequencies. |


**Notes:**


- If the audio contains a doorbell and the CoT says there is a doorbell, score **1**.
- If the audio does not contain dog barking but the CoT claims that a dog is barking, score **0**.
- If the task asks which instrument is playing and the CoT mistakes a piano for a guitar, score **0**.
- A sound described by the name of a different source is misidentified, even when the CoT hedges, so score **0**.
- If the bell rings three times and the CoT says it rings three times, score **1**.
- If the bell rings three times but the CoT says it rings twice, score **0**.
- If the task asks which sound occurs more often and the CoT chooses the wrong sound, score **0**.
- “How many speakers are there?” and “How many times does Speaker A speak?” are both scored here.
- If the CoT states the right count but then picks an option that does not match it, score **1** here: the mistake is in the decision (Reasoning / Decision Validity).


---


## 2. Speech / Semantic Content


**Score range:** 0–1


**Meaning:**  
This metric evaluates whether the CoT correctly understands spoken or sung language content, such as speech, lyrics, dialogue, names, numbers, instructions, or factual statements.


Mark this metric as **N/A** if the task does not involve speech, lyrics, or language content.


This metric asks: **Does the CoT correctly understand what is being said or sung?**


| Score | Meaning |
|---:|---|
| 1 | The CoT correctly understands the task-critical speech or lyrical content. Key words, numbers, names, instructions, and meanings are correctly represented. |
| 0 | The CoT mishears or misinterprets task-critical speech content in a way that affects the reasoning or final answer. |


**Notes:**


- If the speaker says “the meeting starts at five” and the CoT states that the meeting starts at five, score **1**.
- If the speaker says “five” but the CoT states “nine,” score **0**.
- If there is speech in the background but the task does not depend on its semantic content, this metric may be marked **N/A**.


---


## 3. Temporal Ordering


**Score range:** 0–1


**Meaning:**  
This metric evaluates whether what the CoT says about when sounds happen is correct, including order, simultaneity, duration, onset/offset, or speaker turn order. This metric focuses on **when things happen**, not **how many times they happen**. Unless the CoT says otherwise, order means the order in which sounds start.


| Score | Meaning |
|---:|---|
| 1 | Every timing relationship the CoT states is correct. It may leave out sounds that do not matter for the question. |
| 0 | At least one timing relationship the CoT states is wrong, such as two sounds in reversed order. This holds even if the final answer is correct. |


**Notes:**


- If the audio has footsteps and then a doorbell, and the CoT says the doorbell comes first, score **0**.
- “X, then Y” or “X, followed by Y” may skip sounds in between. “Immediately after” or “directly before” must be exact.
- “Finally X” or “X is last” must be true. One exception: when the question is about when sounds **first appear**, the CoT may list only the answer options, or each sound at its first appearance. “Last” then means last in that list.


---


## 4. Acoustic / Paralinguistic Attributes


**Score range:** 0–1


**Meaning:**  
This metric evaluates whether the CoT correctly describes non-semantic audio features, such as pitch, rhythm, tempo, volume, timbre, tone, emotion, stress, prosody, accent, background noise, reverberation, or sound quality.


| Score | Meaning |
|---:|---|
| 1 | Every acoustic or paralinguistic attribute the CoT describes is supported by the audio. |
| 0 | The CoT gets an acoustic or paralinguistic attribute wrong. |


**Examples:**


- **Audio:** A speaker sounds slightly nervous and hesitant.  
  **CoT:** “The speaker sounds angry.”  
  **Score:** 0  
  **Reason:** The emotion is wrong: the speaker is nervous, not angry.


- **Audio:** A speaker sounds cheerful, with laughter and rising intonation.  
  **CoT:** “The speaker sounds sad and disappointed.”  
  **Score:** 0  
  **Reason:** The described emotion is directly contradicted by the audio.


- **Audio:** A slow piano melody plays with soft background strings.  
  **CoT:** “A slow, soft piano melody plays.”  
  **Score:** 1  
  **Reason:** Every attribute it describes, the instrument, the tempo and the volume, is right.


- **Audio:** A solo acoustic guitar is clearly strumming.  
  **CoT:** “The main instrument is a piano.”  
  **Score:** 0  
  **Reason:** The task-critical instrument attribute is wrong.


---


## 5. Evidence Attribution / Target Binding


**Score range:** 0–2


**Meaning:**  
This metric evaluates whether the CoT correctly assigns audio evidence to the correct task-relevant target. The target may be a speaker, event, role, answer choice, time segment, audio clip, or final decision target.


This metric is about whether the CoT uses the right evidence for the right target. A CoT may hear the correct evidence but still assign it to the wrong speaker, option, event, clip, or time segment.


| Score | Meaning |
|---:|---|
| 2 | The CoT correctly attributes audio evidence to the correct speaker, event, role, answer choice, time segment, audio clip, or decision target. |
| 1 | The CoT uses relevant evidence, but the attribution is incomplete, ambiguous, or slightly mismatched. The issue weakens the reasoning but does not fully invalidate it. |
| 0 | The CoT assigns otherwise correct audio evidence to the wrong speaker, event, role, option, time segment, audio clip, or conclusion. |


**Examples:**


- **Audio:** Speaker B says, “Turn left at the next street.”  
  **CoT:** “One of the speakers gives a direction.”  
  **Score:** 1  
  **Reason:** The CoT detects the relevant instruction, but does not clearly attribute it to Speaker B.


- **Audio:** Speaker B says, “Turn left at the next street.”  
  **CoT:** “Speaker A gives the direction.”  
  **Score:** 0  
  **Reason:** The evidence is assigned to the wrong speaker.


- **Audio:** The first sound is a dog bark; the second sound is a doorbell.  
  **CoT:** “The clip contains a dog bark, so the second sound is a dog bark.”  
  **Score:** 0  
  **Reason:** The CoT uses evidence from the wrong time segment.


- **Audio:** Clip 1 has piano; Clip 2 has violin.  
  **CoT:** “One clip contains a violin-like sound.”  
  **Score:** 1  
  **Reason:** The CoT detects relevant evidence but does not bind it to Clip 2.


---


## 6. Reasoning / Decision Validity


**Score range:** 0–2


**Meaning:**  
This metric evaluates whether the CoT makes a valid inference from its audio observations to the final answer. It covers comparison, elimination, causal reasoning, commonsense reasoning, domain knowledge, and final answer selection.


This metric should focus on reasoning errors, not perception errors. If the CoT starts from an incorrect audio observation but reasons logically from that mistaken premise, the main penalty should usually go to the relevant perception or attribution metric, not automatically to this metric.


| Score | Meaning |
|---:|---|
| 2 | The CoT makes a valid and well-supported inference from the audio evidence to the final answer. Comparisons, eliminations, causal claims, and decision rules are reasonable. |
| 1 | The CoT is directionally reasonable but has incomplete justification, weak comparison, a mild unsupported leap, or an underexplained final decision. |
| 0 | The CoT contains a clear reasoning error, contradiction, invalid elimination, unsupported causal claim, incorrect comparison, or final answer that does not follow from the stated evidence. |


**Examples:**


- **Audio:** Piano and violin are heard in a slow orchestral texture.  
  **CoT:** “The clip has piano and violin, so it is probably classical.”  
  **Score:** 1  
  **Reason:** The conclusion is plausible, but the CoT does not compare against other options or explain the decision sufficiently.


- **Audio:** Piano and violin are heard in a slow orchestral texture.  
  **CoT:** “The clip has piano and violin, so it must be hip-hop.”  
  **Score:** 0  
  **Reason:** The conclusion does not follow from the stated evidence.


- **Audio:** A dog barks several times.  
  **CoT:** “The audio contains dog barking, so we should eliminate the option ‘dog barking.’”  
  **Score:** 0  
  **Reason:** The CoT applies an invalid decision rule.


- **Audio:** A person says “I’m sorry” in a quiet, hesitant voice.  
  **CoT:** “The speaker says ‘I’m sorry,’ so the answer is apologetic.”  
  **Score:** 1  
  **Reason:** The answer is reasonable, but the CoT gives only a shallow justification and ignores the supporting tone.


