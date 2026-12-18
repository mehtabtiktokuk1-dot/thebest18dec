#!/usr/bin/env python3
"""Guided Stream Clipper UI.

Run with: python ui.py
The app can dispatch to an existing GitHub Actions workflow or run clipper.py locally.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import requests
import gradio as gr

ROOT = Path(__file__).resolve().parent
WORKFLOW_FILE = "clipper.yml"
GITHUB_API = "https://api.github.com"


def _clean(v, default=""):
    return default if v is None else str(v).strip()


def build_extra(niche, face_detector, speech_engine, cohere_model, post_encode,
                track, deep, events, tighten, audio_language="en"):
    """Build the workflow's existing `extra` input without increasing its 25 input count."""
    values = {
        "face_detector": face_detector or "ensemble",
        "speech_engine": speech_engine or "auto",
        "cohere_model": cohere_model or "cohere-transcribe-2.0-nano",
        "post_encode": post_encode or "off",
        "audio_language": _clean(audio_language, "en"),
        "track": "true" if track else "false",
    }
    if niche in ("podcast", "irl"):
        values["deep"] = deep or "auto"
        values["tighten"] = tighten or "auto"
    if niche == "irl":
        values["events"] = events or "auto"
    return shlex.join([f"{k}={v}" for k, v in values.items()])


def _workflow_inputs(url, niche, mode, style, num_clips, clip_len, prompt, language, whisper_model,
                     quality, resolution, captions, hook, layout, facecam, cam_size, game_fit, extra):
    """Map guided controls onto the existing fixed workflow_dispatch schema."""
    return {
        "url": _clean(url),
        "mode": _clean(mode, "auto"),
        "niche": _clean(niche, "general"),
        "style": _clean(style, "auto"),
        "num_clips": str(int(num_clips)),
        "clip_len": str(int(clip_len)),
        "layout": _clean(layout, "auto"),
        "facecam": _clean(facecam, "auto"),
        "cam_size": str(int(cam_size)),
        "game_fit": _clean(game_fit, "auto"),
        "captions": bool(captions),
        "hook": bool(hook),
        "prompt": _clean(prompt),
        "language": _clean(language, "auto"),
        "whisper_model": _clean(whisper_model, "base"),
        "quality": _clean(quality, "auto"),
        "resolution": str(resolution),
        "extra": _clean(extra),
    }


def dispatch_github(repo, branch, token, inputs):
    repo = _clean(repo).strip("/")
    if repo.count("/") != 1:
        raise ValueError("GitHub repository must be written as owner/repository.")
    owner, name = repo.split("/", 1)
    if not token:
        raise ValueError("GitHub token missing. Create a fine-grained token with Actions: Read and write for this repository.")
    url = f"{GITHUB_API}/repos/{quote(owner)}/{quote(name)}/actions/workflows/{WORKFLOW_FILE}/dispatches"
    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        json={"ref": _clean(branch, "main"), "inputs": inputs},
        timeout=30,
    )
    if response.status_code not in (201, 204):
        detail = (response.text or "")[:700]
        raise RuntimeError(f"GitHub dispatch failed (HTTP {response.status_code}). {detail}")
    actions_url = f"https://github.com/{owner}/{name}/actions/workflows/{WORKFLOW_FILE}"
    return actions_url


def local_command(url, niche, mode, style, num_clips, clip_len, prompt, language, whisper_model,
                  quality, resolution, captions, hook, layout, facecam, cam_size, game_fit,
                  face_detector, speech_engine, cohere_model, post_encode, track, deep, events, tighten,
                  audio_language="en"):
    cmd = [sys.executable, str(ROOT / "clipper.py"), "--url", _clean(url), "--mode", _clean(mode, "auto"),
           "--niche", _clean(niche, "general"), "--style", _clean(style, "auto"),
           "--num-clips", str(int(num_clips)), "--clip-len", str(int(clip_len)),
           "--prompt", _clean(prompt), "--language", _clean(language, "auto"),
           "--whisper-model", _clean(whisper_model, "base"), "--quality", _clean(quality, "auto"),
           "--resolution", str(int(resolution)), "--layout", _clean(layout, "auto"),
           "--facecam", _clean(facecam, "auto"), "--cam-size", str(int(cam_size)),
           "--game-fit", _clean(game_fit, "auto"), "--face-detector", _clean(face_detector, "ensemble"),
           "--speech-engine", _clean(speech_engine, "auto"), "--cohere-model", _clean(cohere_model, "cohere-transcribe-2.0-nano"),
           "--post-encode", _clean(post_encode, "off")]
    if captions:
        cmd.append("--captions")
    else:
        cmd.append("--no-captions")
    if hook:
        cmd.append("--hook")
    else:
        cmd.append("--no-hook")
    extra = build_extra(niche, face_detector, speech_engine, cohere_model, post_encode, track, deep, events,
                        tighten, audio_language=audio_language)
    cmd += ["--set", extra]
    return cmd


def run_job(url, niche, backend, repo, branch, token, mode, style, num_clips, clip_len, prompt,
            language, whisper_model, speech_engine, cohere_model, face_detector, quality, resolution,
            captions, hook, post_encode, layout, facecam, cam_size, game_fit, track, deep, events, tighten,
            audio_language="en"):
    if not _clean(url):
        yield "Please paste a video or stream link first."
        return
    if backend == "GitHub Actions (cloud)":
        try:
            extra = build_extra(niche, face_detector, speech_engine, cohere_model, post_encode,
                                track, deep, events, tighten, audio_language=audio_language)
            inputs = _workflow_inputs(url, niche, mode, style, num_clips, clip_len, prompt, language,
                                      whisper_model, quality, resolution, captions, hook, layout,
                                      facecam, cam_size, game_fit, extra)
            actions_url = dispatch_github(repo, branch, token, inputs)
            yield ("Workflow dispatched successfully. Open your repository's Actions page to watch progress:\n\n"
                   f"{actions_url}\n\nYour token is used only for this request and is not saved by this app.")
        except Exception as exc:
            yield f"Could not start GitHub Actions: {type(exc).__name__}: {exc}"
        return

    cmd = local_command(url, niche, mode, style, num_clips, clip_len, prompt, language, whisper_model,
                        quality, resolution, captions, hook, layout, facecam, cam_size, game_fit,
                        face_detector, speech_engine, cohere_model, post_encode, track, deep, events, tighten,
                        audio_language=audio_language)
    yield "Starting local Stream Clipper…\n" + shlex.join(cmd[:12]) + " …"
    try:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        recent = []
        assert proc.stdout is not None
        for line in proc.stdout:
            recent.append(line.rstrip())
            recent = recent[-35:]
            yield "\n".join(recent)
        code = proc.wait()
        if code == 0:
            yield "\n".join(recent + ["\nCompleted. Check the project's output/ folder for clips."])
        else:
            yield "\n".join(recent + [f"\nClipper exited with code {code}."])
    except Exception as exc:
        yield f"Local run failed: {type(exc).__name__}: {exc}"


def _show_options(url, niche):
    """Show exactly one niche panel and constrain the style menu to that niche."""
    if not _clean(url):
        return (gr.update(visible=False),) * 5 + (gr.update(), "Paste a link before opening niche settings.")
    mapping = {"gaming": 0, "podcast": 1, "irl": 2, "general": 3}
    style_choices = {
        "gaming": ["auto", "hype", "cinematic", "minimal"],
        "podcast": ["auto", "podcast", "clean", "cinematic", "minimal"],
        "irl": ["auto", "clean", "hype", "cinematic", "minimal"],
        "general": ["auto", "clean", "cinematic", "minimal"],
    }
    chosen = mapping.get(niche, 3)
    return (tuple(gr.update(visible=(i == chosen)) for i in range(4))
            + (gr.update(visible=True), gr.update(choices=style_choices.get(niche, style_choices["general"]), value="auto"),
               "Niche-specific controls loaded. Only the selected niche and its editing styles are shown."))


with gr.Blocks(title="Stream Clipper — Guided Studio") as demo:
    gr.Markdown("# Stream Clipper · Guided Studio\nPaste a link, choose the content niche, and only that niche's editing controls will appear.")
    with gr.Row():
        url = gr.Textbox(label="Video / stream link", placeholder="https://www.youtube.com/watch?v=…", scale=4)
        niche = gr.Dropdown(["gaming", "podcast", "irl", "general"], value="gaming", label="Content niche", scale=1)
    open_btn = gr.Button("Continue to niche settings", variant="primary")
    settings = gr.Group(visible=False)
    with settings:
        with gr.Row():
            backend = gr.Radio(["GitHub Actions (cloud)", "This computer"], value="GitHub Actions (cloud)", label="Where should it process?")
            mode = gr.Dropdown(["auto", "vod", "live", "analyze", "preview"], value="auto", label="Processing mode")
        with gr.Accordion("Common editing settings", open=True):
            with gr.Row():
                style = gr.Dropdown(["auto", "hype", "clean", "podcast", "cinematic", "minimal"], value="auto", label="Editing style")
                num_clips = gr.Slider(1, 30, value=5, step=1, label="Clips to create")
                clip_len = gr.Slider(15, 180, value=45, step=5, label="Target clip length (seconds)")
            prompt = gr.Textbox(label="What moments should it find? (optional)", placeholder="e.g. funny arguments, big reactions, key discussion points")
            with gr.Row():
                captions = gr.Checkbox(value=True, label="Word-synced captions")
                hook = gr.Checkbox(value=True, label="Opening hook headline")
                quality = gr.Dropdown(["auto", "fast", "high", "max"], value="auto", label="Render quality")
                resolution = gr.Dropdown([1080, 1440], value=1080, label="Output resolution")
        with gr.Accordion("Face tracking + transcription engines", open=True):
            with gr.Row():
                face_detector = gr.Dropdown(["ensemble", "yunet", "mediapipe"], value="ensemble", label="Face detector (recommended: ensemble)")
                language = gr.Dropdown(["auto", "en", "ur", "hi", "ar", "es", "fr", "de", "pt", "ja", "zh"], value="auto", label="Spoken / transcription language")
                audio_language = gr.Dropdown(["en", "auto", "es", "ur", "hi", "ar", "fr", "de", "pt", "ja", "zh", "it", "ru", "ko"], value="en", label="YouTube audio track to download")
            gr.Markdown("**These are separate settings:** Spoken language controls transcription. YouTube audio track controls which dubbed/original audio yt-dlp downloads. English is selected by default; if unavailable, the job stops with a clear message instead of silently switching to Spanish. Choose `auto` only when you want YouTube's default track.")
            with gr.Row():
                speech_engine = gr.Dropdown(["auto", "deepgram", "cohere", "whisper"], value="auto", label="Transcription engine")
                cohere_model = gr.Dropdown(["cohere-transcribe-2.0-nano", "cohere-transcribe-2.0"], value="cohere-transcribe-2.0-nano", label="Cohere model")
                whisper_model = gr.Dropdown(["tiny", "base", "small", "medium", "distil-large-v3", "large-v3-turbo"], value="base", label="Whisper fallback model")
                post_encode = gr.Dropdown(["off", "handbrake"], value="off", label="Optional HandBrake pass")
            gr.Markdown("Auto prefers Deepgram Nova-3 for an explicitly selected supported language (including Hindi/Urdu), then Cohere where supported; otherwise it uses local Whisper. Add `DEEPGRAM_API_KEY` / `COHERE_API_KEY` to GitHub Secrets for cloud transcription.")
        niche_panels = []
        with gr.Group(visible=True) as gaming_panel:
            gr.Markdown("### Gaming controls")
            with gr.Row():
                gaming_layout = gr.Dropdown(["auto", "split", "pip", "fill", "blur"], value="auto", label="Gameplay + facecam layout")
                facecam = gr.Dropdown(["auto", "none", "top-left", "top-right", "bottom-left", "bottom-right"], value="auto", label="Facecam position")
                cam_size = gr.Slider(20, 40, value=25, step=1, label="Facecam size (%)")
                game_fit = gr.Dropdown(["auto", "smart", "fill", "wide"], value="auto", label="Gameplay framing")
        with gr.Group(visible=False) as podcast_panel:
            gr.Markdown("### Podcast controls")
            with gr.Row():
                podcast_layout = gr.Dropdown(["auto", "talk", "duo", "fill"], value="auto", label="Speaker layout")
                deep = gr.Dropdown(["auto", "on", "off"], value="auto", label="Full-transcript analysis")
                tighten = gr.Dropdown(["auto", "off", "light", "medium"], value="auto", label="Remove long pauses")
        with gr.Group(visible=False) as irl_panel:
            gr.Markdown("### IRL controls")
            with gr.Row():
                irl_layout = gr.Dropdown(["auto", "talk", "duo", "fill"], value="auto", label="Person / duo framing")
                events = gr.Dropdown(["auto", "on", "off"], value="auto", label="Laughter / scream / cheer detection")
                irl_deep = gr.Dropdown(["auto", "on", "off"], value="auto", label="Full-transcript analysis")
                irl_tighten = gr.Dropdown(["auto", "off", "light", "medium"], value="auto", label="Remove long pauses")
        with gr.Group(visible=False) as general_panel:
            gr.Markdown("### General video controls")
            general_layout = gr.Dropdown(["auto", "fill", "blur", "letterbox"], value="auto", label="Framing")
        with gr.Accordion("GitHub Actions connection (cloud processing)", open=True):
            gr.Markdown("Enter `owner/repository`, branch and a fine-grained token with **Actions: Read and write** permission for that repo. The token is not stored by this app. Keep this UI private; do not expose it with a public share link.")
            with gr.Row():
                repo = gr.Textbox(label="GitHub repository", placeholder="owner/repository", value=os.getenv("GH_REPOSITORY", ""))
                branch = gr.Textbox(label="Branch", value=os.getenv("GH_BRANCH", "main"))
            token = gr.Textbox(label="GitHub token (cloud mode only)", type="password", value=os.getenv("GH_TOKEN", ""))
        run_btn = gr.Button("Start clipping", variant="primary")
        status = gr.Textbox(label="Job status / logs", lines=12, interactive=False)

    open_btn.click(_show_options, inputs=[url, niche], outputs=[gaming_panel, podcast_panel, irl_panel, general_panel, settings, style, status])
    niche.change(_show_options, inputs=[url, niche], outputs=[gaming_panel, podcast_panel, irl_panel, general_panel, settings, style, status])

    def _submit(url_v, niche_v, backend_v, repo_v, branch_v, token_v, mode_v, style_v, num_v, len_v, prompt_v,
                lang_v, audio_lang_v, whisper_v, engine_v, cohere_v, detector_v, quality_v, resolution_v, captions_v, hook_v,
                post_v, g_layout, p_layout, i_layout, gen_layout, facecam_v, cam_size_v, game_fit_v,
                deep_v, irl_deep_v, events_v, tighten_v, irl_tighten_v):
        if niche_v == "gaming":
            layout_v, track_v, deep_opt, events_opt, tighten_opt = g_layout, True, "auto", "auto", "auto"
        elif niche_v == "podcast":
            layout_v, track_v, deep_opt, events_opt, tighten_opt = p_layout, True, deep_v, "auto", tighten_v
        elif niche_v == "irl":
            layout_v, track_v, deep_opt, events_opt, tighten_opt = i_layout, True, irl_deep_v, events_v, irl_tighten_v
        else:
            layout_v, track_v, deep_opt, events_opt, tighten_opt = gen_layout, True, "auto", "auto", "auto"
        return run_job(url_v, niche_v, backend_v, repo_v, branch_v, token_v, mode_v, style_v, num_v, len_v,
                       prompt_v, lang_v, whisper_v, engine_v, cohere_v, detector_v, quality_v, resolution_v,
                       captions_v, hook_v, post_v, layout_v, facecam_v if niche_v == "gaming" else "auto",
                       cam_size_v, game_fit_v if niche_v == "gaming" else "auto", track_v, deep_opt,
                       events_opt, tighten_opt, audio_language=audio_lang_v)

    run_btn.click(
        _submit,
        inputs=[url, niche, backend, repo, branch, token, mode, style, num_clips, clip_len, prompt,
                language, audio_language, whisper_model, speech_engine, cohere_model, face_detector, quality, resolution,
                captions, hook, post_encode, gaming_layout, podcast_layout, irl_layout, general_layout,
                facecam, cam_size, game_fit, deep, irl_deep, events, tighten, irl_tighten],
        outputs=status,
    )

if __name__ == "__main__":
    demo.launch(server_name=os.getenv("CLIPPER_UI_HOST", "127.0.0.1"),
                server_port=int(os.getenv("CLIPPER_UI_PORT", "7860")), share=False)
