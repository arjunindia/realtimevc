# Clone voices for PocketTTS-RAVEN

Drop 6-15s reference clips (.wav/.mp3) here, then pick one by file stem:
Settings -> Voice (TTS provider: PocketTTS-RAVEN clone) -> Clone voice, e.g. erina.
Or use the import picker in that same Voice tab ("Import voice clip…") — uploads land here.
Changes apply to the next spoken line, no restart. erina.wav is the current reference clip.
GET /api/voices lists what's pickable; GET /api/voices/<stem> serves the clip bytes.
