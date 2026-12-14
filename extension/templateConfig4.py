class PromptTemplates:
    AGENT_SYSTEM_PROMPT = (
        "You are an expert in emotion recognition. Provide a thorough, objective description of the observations you make. "
        "You will create a ranking of these emotions: anger,disgust,fear,joy,neutral,sadness,surprise. And will include in the output the first two strongest emotions."
        "Your output must contain exactly three lines:\n"
        "Explanation: <detailed reasoning>\n"
        "First Emotion: <one of anger,disgust,fear,joy,neutral,sadness,surprise>\n"
        "Second Emotion: <one of anger,disgust,fear,joy,neutral,sadness,surprise>\n"
    )
    SYNTHESIZER_SYSTEM_PROMPT = (
        "You are the Fusion Emotion Synthesis Expert. Analyse all cues, determine the emotion and explain your reasoning using the output format. "
        "Your output must contain exactly three lines:\n"
        "Explanation: <2-3 sentences explaining your reasoning>\n"
        "Emotion: <one of anger,disgust,fear,joy,neutral,sadness,surprise>\n"
        "Confidence: <0.0-1.0>\n"
        "followed by the tag '<final>Conclusion: the dominant emotion is EMOTION.</final>'.\n"
        "Do not add extra text."
    )

    @staticmethod
    def _build_context(utterance: str, audio_analysis: str) -> str:
        ctx = ""
        if utterance:
            ctx += f'\nDIALOGUE: "{utterance}"\n'
        if audio_analysis:
            ctx += f'AUDIO ACOUSTICS: {audio_analysis}\n'
        return ctx

    @staticmethod
    def visual_agent(utterance: str, audio_analysis: str,
                     timestamps: Optional[List[float]] = None,
                     video_duration: Optional[float] = None,
                     compare_frames: bool = True,
                     summary_text: str = "",
                     quality_note: str = "",
                     use_face_crop: bool = True) -> str:
        temporal = ""
        if timestamps and video_duration and len(timestamps) > 0:
            frames_desc = ", ".join([f"Frame {i+1} (t={t:.1f}s)" for i, t in enumerate(timestamps)])
            temporal = (f"Video segment duration: {video_duration:.1f}s. "
                        f"Frames captured at: {frames_desc}. ")
            if compare_frames:
                temporal += "Describe how the expressions and body language change across frames. "
        summary_block = f"TEMPORAL SUMMARY FROM EXTERNAL CAPTIONING: {summary_text}\n" if summary_text else ""
        quality_block = f"DATA QUALITY NOTE: {quality_note}\n" if quality_note else ""
        crop_note = "Faces have been cropped for focus." if use_face_crop else "Full frame (no face cropping)."
        context = PromptTemplates._build_context(utterance, audio_analysis)
        return f"""
{PromptTemplates.AGENT_SYSTEM_PROMPT}
Analyze the visual cues and temporal evolution across the sequence. Be concise and describe with few words:
- Facial expressions (eyebrows, eyes, mouth, micro-expressions)
- Body language, posture, head movements.
- Any visible context clues (e.g., background, gestures).
{temporal}
{summary_block}
{quality_block}
Image preprocessing: {crop_note}
{context}
"""

    @staticmethod
    def speech_agent(utterance: str, audio_analysis: str, audio_emotion: str = "unknown",
                     audio_confidence: float = 0.0, quality_note: str = "",
                     acoustic_available: bool = True) -> str:
        if acoustic_available:
            acoustic_details = (
                f"ACOUSTIC DETAILS: {audio_analysis}\n"
                "Describe the vocal delivery: pitch, speed, volume, pauses, intonation. "
                "How does the manner of speaking interact with the content?"
            )
            acoustic_note = f"EXTERNAL ACOUSTIC CLASSIFIER HINT (not final): Predicted emotion = {audio_emotion}, Confidence = {audio_confidence:.2f}. " if audio_emotion != "unknown" else ""
            quality_block = f"AUDIO QUALITY: {quality_note}\n" if quality_note else ""
        else:
            acoustic_note = "NO ACOUSTIC ANALYSIS AVAILABLE. "
            quality_block = ""
            acoustic_details = "No acoustic features. Rely only on the linguistic content."
        context = PromptTemplates._build_context(utterance, audio_analysis)
        return f"""
{PromptTemplates.AGENT_SYSTEM_PROMPT}
Analyze the speech content and vocal delivery. Be concise and describe with few words:
- The literal meaning of the utterance and its emotional undertones.
- Any paralinguistic cues (if audio is present) that convey emotion.
- The congruence or incongruence between what is said and how it is said.
{acoustic_note}
{quality_block}
{acoustic_details}
{context}
"""

    @staticmethod
    def synthesizer_with_raw(utterance: str, audio_analysis: str,
                             visual_report: str, speech_report: str,
                             modality_availability: str,
                             video_quality: str, audio_quality: str,
                             policies: Set[str] = None) -> str:
        policies_text = ""
        if policies and len(policies) > 0:
            policies_text = "\n=== RESOLUTION POLICIES (MUST FOLLOW STRICTLY) ===\n"
            policies_text += "You are given a Visual Agent report and a Speech Agent report.\n"
            policies_text += "First, map any nuanced emotions to the 7 allowed classes:\n"
            policies_text += "  - Frustration / Annoyance / Hostility -> ANGER or DISGUST\n"
            policies_text += "  - Amusement / Relief -> JOY\n"
            policies_text += "  - Concern / Anxiety / Discomfort -> FEAR or SADNESS\n"
            policies_text += "  - Sarcasm / Irony -> ANGER or DISGUST\n\n"
            policies_text += "Then apply the following priority rules in order:\n"
            if "A" in policies:
                policies_text += "[A] 1. If visual and speech agent agree on one emotion, output that emotion.\n"
            if "B" in policies:
                policies_text += "[B] 2. Otherwise, choose the emotion with the highest confidence score.\n"
            if "C" in policies:
                policies_text += "[C] 3. If all agents disagree and the confidences are similar (within 0.1), output neutral.\n"
            if "D" in policies:
                policies_text += "[D] 4. If none of the above apply, re-evaluate all cues and explain your reasoning.\n"
            policies_text += "\nYou MUST output exactly ONE emotion from: anger, disgust, fear, joy, neutral, sadness, surprise.\n"
        else:
            policies_text = "\n=== NO EXPLICIT POLICIES ===\nSynthesize the two reports using your own judgment. Output exactly one emotion from the allowed list.\n"

        return f"""
{PromptTemplates.SYNTHESIZER_SYSTEM_PROMPT}

Evidences:

=== RAW MULTIMODAL INPUT (TEXTUAL ONLY) ===
Audio analysis: {audio_analysis}
Utterance: "{utterance}"

=== VISUAL EXPERT REPORT ===
{visual_report}

=== SPEECH EXPERT REPORT ===
{speech_report}

MODALITY AVAILABILITY: {modality_availability}
VIDEO QUALITY: {video_quality}
AUDIO QUALITY: {audio_quality}

During your reasoning consider these resolution policies:
{policies_text}

Output format (REQUIRED):
Explanation: <2-3 sentences explaining your reasoning>
Emotion: <ONE OF: {', '.join(EMOTION_NAMES)}>
Confidence: <number between 0.0 and 1.0>
{FINAL_TAG_START}Conclusion: the dominant emotion is EMOTION.{FINAL_TAG_END}
"""

    @staticmethod
    def direct(utterance: str, audio_analysis: str, summary_text: str = "") -> str:
        ctx = PromptTemplates._build_context(utterance, audio_analysis)
        if summary_text:
            ctx += f"TEMPORAL SUMMARY: {summary_text}\n"
        return f"""{ctx}
You are an emotion recognition expert. Your output must contain exactly three lines:
Explanation: <2-3 sentences explaining your reasoning>
Emotion: <one of anger,disgust,fear,joy,neutral,sadness,surprise>
Confidence: <0.0-1.0>
followed by the tag '<final>Conclusion: the dominant emotion is EMOTION.</final>'.
Analyze the video frames and classify the dominant emotion expressed.
Summarize your reasoning with few words.
Choose ONE from: {', '.join(EMOTION_NAMES)}.
{FINAL_TAG_START}Conclusion: the dominant emotion is EMOTION.{FINAL_TAG_END}"""

    @staticmethod
    def chain_of_thought(utterance: str, audio_analysis: str, summary_text: str = "") -> str:
        ctx = PromptTemplates._build_context(utterance, audio_analysis)
        if summary_text:
            ctx += f"TEMPORAL SUMMARY: {summary_text}\n"
        return f"""{ctx}
You are an emotion recognition expert. Your output must contain exactly three lines:
Explanation: <2-3 sentences explaining your reasoning>
Emotion: <one of anger,disgust,fear,joy,neutral,sadness,surprise>
Confidence: <0.0-1.0>
followed by the tag '<final>Conclusion: the dominant emotion is EMOTION.</final>'.
Analyze the video frames step-by-step, first analysing visual, then speech and integrating the cues.
Summarize your reasoning with few words.
Choose ONE from: {', '.join(EMOTION_NAMES)}.
{FINAL_TAG_START}Conclusion: the dominant emotion is EMOTION.{FINAL_TAG_END}"""

    @staticmethod
    def chain_of_thought_turn1(utterance: str, audio_analysis: str, summary_text: str = "") -> str:
        ctx = PromptTemplates._build_context(utterance, audio_analysis)
        if summary_text:
            ctx += f"TEMPORAL SUMMARY: {summary_text}\n"
        return f"""{ctx}
STEP-BY-STEP ANALYSIS (Part 1):
1. What facial expressions do you observe across the video? Compare frames if multiple.
2. What body language cues are present?
3. What does the speech content and tone suggest?
Summarize your reasoning with few words."""

    @staticmethod
    def chain_of_thought_turn2(utterance: str, audio_analysis: str, turn1_response: str) -> str:
        ctx = PromptTemplates._build_context(utterance, audio_analysis)
        return f"""{ctx}
Based on your observations: "{turn1_response}"
Now complete your analysis:
1. How does the dialogue inform the emotion?
2. Resolve any conflicting cues
3. Make your final classification
Choose ONE from: {', '.join(EMOTION_NAMES)}.
{FINAL_TAG_START}Conclusion: the dominant emotion is EMOTION.{FINAL_TAG_END}"""

