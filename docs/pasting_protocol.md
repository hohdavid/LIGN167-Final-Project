# Pasting protocol (one page)

**Do this only after** your own ratings in `tools/rate.html` are finished. The prompts show the hypotheses and the replies describe readings, so looking at them earlier would un-blind you.

## Setup (once)

- Open `tools/paste_station.html` in **Chrome** (double-click). It works offline and saves progress in this browser, so use the same browser on the same computer throughout.
- Models: **Claude Opus 5.5** and **Claude Sonnet 5.5** at claude.ai, and **Gemini 4 Hydrogen** in the Gemini app.
- **Claude:** turn memory off (Settings → memory / "reference past chats" off) and use a **temporary chat** for every prompt.
- **Gemini:** turn **memory and personalization off** and use a **regular (not temporary) chat** with the model picker fixed to **4 Hydrogen**. Gemini's temporary chat only offers "Auto" model routing, so we couldn't control which model answered there. The paste station leaves the "Temporary chat" box unchecked for Gemini prompts; `ingest_pasted.py` reports it as information, never as an error.
- **Note on the recorded box state (actual run, 2026-12-09):** the Gemini prompts were pasted into regular chats with memory and personalization off, but the paste station's "Temporary chat" box stayed checked for all Gemini prompts. The recorded box state for Gemini therefore does **not** reflect the actual chat setup. The analysis takes the setup from the project settings (`config.CHAT_SETUP`), and the pasted data were left unchanged.

## For every prompt

1. The paste station shows the next prompt and **which model** to use. Follow its order (`prompts_to_paste/CHECKLIST.md` has the same order): it rotates models so a bad day or a usage limit doesn't hit one model only.
2. Start a **brand-new chat** (temporary for Claude; regular with 4 Hydrogen selected for Gemini). Never reuse a chat for a second prompt, and never put two prompts in one chat.
3. Select the right model in the app's model picker. Click **Copy prompt** and paste it **unchanged**. Don't add or edit anything.
4. Type the **exact model name shown in the app** (e.g. the label in the model picker) and check the date.
5. Copy the model's **whole reply** into part 1 (the copy button under the reply works well).
   - **Cut off?** Type `continue` in the **same chat**, then click **+ Add part** and paste the continuation. Repeat as needed.
   - **Red errors?** Click **Copy re-ask message**, send it **in the same chat**, and paste the answer as a new part. If the reply is hopeless (refusal, wrong format twice), click **Log failed attempt** and start again in a new chat.
6. When the box turns green, click **Save & go to next**.

## Rules

- One prompt = one new chat. Never edit prompts. Don't "regenerate" a reply to get a nicer one; the first complete, valid answer counts.
- Don't explain, correct or discuss items with the model.
- If a model's usage limit runs out, click **Next →** to the next prompt for a different model and come back later.
- Click **Download results** at the end of every session (it's your backup), and put the newest file in `data/llm_outputs/raw/`. Then run `python scripts/ingest_pasted.py`.

## Why

We can't set temperature or seeds in chat apps, so we control what we can: identical prompts, a fresh chat for every prompt with memory off (temporary chats for Claude; for Gemini a regular chat with memory and personalization off, so that the model can be pinned), recorded model names and dates, and three rating runs whose agreement we report. All three models see exactly the same chunks of items in the same order.
