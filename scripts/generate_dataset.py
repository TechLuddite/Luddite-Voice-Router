#!/usr/bin/env python3
"""Generate stratified, voice-realistic train and held-out eval JSONL datasets
for Omarchy Voice Router fine-tuning.

Train and eval splits use strictly disjoint phrasing templates and held-out
entities so evaluation measures genuine natural-language generalization rather
than template memorization.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from typing import Any

from schema import ROUTER_SYSTEM_PROMPT, validate_tool_call

THEMES: list[tuple[str, list[str]]] = [
    ("tokyo-night", ["tokyo night", "tokyo-night", "tokyo knight"]),
    ("gruvbox", ["gruvbox", "groove box", "gruv box"]),
    ("catppuccin", ["catppuccin", "cat puccin", "catppuccin mocha"]),
    ("catppuccin-latte", ["catppuccin latte", "latte", "cat puccin latte"]),
    ("nord", ["nord", "nordic"]),
    ("rose-pine", ["rose pine", "rose-pine"]),
    ("everforest", ["everforest", "ever forest"]),
    ("kanagawa", ["kanagawa"]),
    ("matte-black", ["matte black", "matte-black"]),
    ("ristretto", ["ristretto"]),
    ("hackerman", ["hackerman", "hacker man"]),
    ("ethereal", ["ethereal"]),
    ("flexoki-light", ["flexoki light", "flexoki", "flexoki-light"]),
    ("afterglow", ["afterglow", "after glow"]),
    ("anduril-bluechip", ["anduril bluechip", "bluechip"]),
    ("jade-horse", ["jade horse", "jade-horse"]),
    ("last-horizon", ["last horizon"]),
    ("lumon", ["lumon"]),
    ("lupine", ["lupine"]),
    ("miasma", ["miasma"]),
    ("solitude", ["solitude"]),
    ("starship", ["starship"]),
    ("vantablack", ["vantablack", "vanta black"]),
    ("white", ["white", "plain white"]),
]

APPS_TRAIN = [
    ("Spotify", ["spotify", "Spotify", "music app"]),
    ("Discord", ["discord", "Discord"]),
    ("Steam", ["steam", "Steam"]),
    ("Obsidian", ["obsidian", "Obsidian", "my notes"]),
    ("terminal", ["terminal", "a terminal", "alacritty", "the console", "my terminal"]),
    ("browser", ["browser", "the browser", "chromium", "web browser"]),
    ("files", ["files", "file manager", "nautilus", "my files"]),
    ("editor", ["text editor", "neovim", "nvim", "helix", "code editor"]),
    ("Lazygit", ["lazygit", "lazy git"]),
    ("HEY", ["hey", "HEY mail", "my email app"]),
    ("Basecamp", ["basecamp", "Basecamp"]),
    ("Docker", ["docker", "Docker"]),
    ("Activity Monitor", ["activity monitor", "system monitor", "btop"]),
    ("Game Vibes", ["game vibes", "Game Vibes"]),
    ("Disk Usage", ["disk usage"]),
    ("Calculator", ["calculator"]),
    ("Signal", ["signal", "Signal"]),
    ("Firefox", ["firefox", "Firefox"]),
    ("VS Code", ["vs code", "vscode"]),
    ("Dead Cells", ["dead cells", "Dead Cells"]),
    ("Portal 2", ["portal 2", "Portal 2"]),
    ("Stray", ["stray", "Stray"]),
    ("Tmux", ["tmux"]),
    ("Krita", ["krita", "Krita"]),
    ("Inkscape", ["inkscape", "Inkscape"]),
    ("Zed", ["zed", "Zed"]),
    ("Ghostty", ["ghostty", "Ghostty"]),
    ("Hades", ["hades", "Hades"]),
    ("Hollow Knight", ["hollow knight", "Hollow Knight"]),
    ("Celeste", ["celeste", "Celeste"]),
    ("Balatro", ["balatro", "Balatro"]),
    ("RetroArch", ["retroarch", "RetroArch"]),
    ("Moonlight", ["moonlight", "Moonlight"]),
    ("Telegram", ["telegram", "Telegram"]),
    ("Bitwarden", ["bitwarden", "Bitwarden"]),
    ("OBS", ["obs", "OBS", "OBS Studio"]),
    ("MPV", ["mpv", "MPV"]),
    ("Anki", ["anki", "Anki"]),
    ("Zoom", ["zoom", "Zoom"]),
    ("Element", ["element", "Element"]),
]

APPS_EVAL = [
    ("Blender", ["blender", "Blender"]),
    ("GIMP", ["gimp", "GIMP"]),
    ("Thunderbird", ["thunderbird", "Thunderbird"]),
    ("Slack", ["slack", "Slack"]),
    ("Audacity", ["audacity"]),
    ("Kdenlive", ["kdenlive"]),
    ("VLC", ["vlc", "VLC"]),
    ("LibreOffice", ["libreoffice"]),
    ("Obsidian", ["obsidian"]),
    ("Spotify", ["spotify"]),
    ("terminal", ["a new terminal", "terminal"]),
    ("browser", ["my browser"]),
    ("files", ["the file browser"]),
    ("Half-Life 2", ["half life two", "Half-Life 2"]),
    ("Skyrim", ["skyrim"]),
]

PANELS: dict[str, tuple[list[str], list[str]]] = {
    "audio": (
        ["open audio settings", "show sound settings", "pull up the audio mixer", "open volume controls", "can you open sound panel", "bring up audio settings", "open sound mixer", "change audio output device", "show audio devices", "switch output speakers", "microphone and speaker settings", "audio preferences"],
        ["let me see my audio devices", "pop open the sound panel", "bring up speaker settings"],
    ),
    "bluetooth": (
        ["open bluetooth", "bluetooth settings", "pair a bluetooth device", "show bluetooth devices", "can you pull up bluetooth", "connect my headphones in bluetooth", "open bluetooth panel", "pair wireless headphones", "pair a controller", "pair my headset", "manage bluetooth peripherals", "bluetooth pairing menu", "connect wireless earbuds"],
        ["let me pair my earbuds", "bring up the bluetooth menu", "check bluetooth connections"],
    ),
    "network": (
        ["open wifi settings", "show network settings", "connect to wifi", "pull up wifi", "open network panel", "change wifi network", "check my wifi networks", "choose a wifi network", "manage internet connections", "wireless network settings", "network configuration", "switch wifi SSID", "open internet panel"],
        ["let me pick a wifi network", "bring up internet settings", "pop open networking"],
    ),
    "monitor": (
        ["open display settings", "monitor settings", "show monitors", "configure my display", "open monitor panel", "change screen resolution", "display configuration", "arrange my displays", "monitor refresh rate settings", "screen layout panel", "external monitor setup"],
        ["let me adjust my monitor layout", "bring up screen settings", "pop open monitor config"],
    ),
    "clipboard": (
        ["open clipboard", "show clipboard history", "pull up what I copied", "clipboard manager", "show my recent copies", "open the clipboard panel", "view copied items", "clipboard list", "check clipboard"],
        ["let me see my copy history", "bring up the clipboard", "what did I just copy earlier"],
    ),
    "emojis": (
        ["open emoji picker", "show emojis", "pull up the emoji panel", "I want an emoji", "open emojis", "pick an emoji", "emoji keyboard", "find an emoji"],
        ["bring up the emoji menu", "pop open emoji selector"],
    ),
    "menu": (
        ["open the omarchy menu", "show main menu", "open system menu", "pull up the menu", "bring up omarchy menu", "open desktop menu", "launch omarchy main menu", "show the system launcher"],
        ["pop open the main omarchy menu", "show me the desktop menu"],
    ),
    "apps": (
        ["open app launcher", "show all apps", "open the app drawer", "pull up applications", "show installed apps", "browse installed applications", "open application launcher", "show apps list", "all applications menu", "open the app menu"],
        ["bring up the application grid", "let me browse my apps"],
    ),
    "weather": (
        ["open weather", "show the weather", "check the weather forecast", "what's the weather panel say", "pull up weather", "weather forecast", "open weather panel", "show local forecast", "check weather conditions"],
        ["bring up the weather widget", "let me check today's weather"],
    ),
    "speedtest": (
        ["run a speed test", "check my internet speed", "open speedtest", "test network speed", "how fast is my wifi", "run speedtest", "test bandwidth", "check upload and download speed", "network throughput test"],
        ["measure my download speed", "bring up the speed test"],
    ),
    "power": (
        ["open power menu", "show power options", "pull up shutdown menu", "power panel", "open the power menu", "reboot or shutdown options", "sleep and logout menu", "system power menu"],
        ["bring up restart and power options", "let me see the power panel"],
    ),
    "agents": (
        ["open agents panel", "show my agents", "pull up the agents menu", "open AI agents panel", "show coding agents", "manage AI agents", "agents overview", "open agent panel", "view agents", "launch agents menu"],
        ["bring up the agent dashboard", "pop open agents"],
    ),
    "local-models": (
        ["open local models", "show local models panel", "manage local AI models", "pull up local models", "open local ai panel", "view local models", "configure local llm models", "local models manager"],
        ["bring up installed local models", "let me see my local models"],
    ),
    "reminders": (
        ["open reminders", "show my reminders", "pull up reminders panel", "check my reminders", "view reminders", "reminders panel", "list my reminders"],
        ["bring up the reminders list", "let me see my reminders"],
    ),
}

URLS_TRAIN = [
    ("github.com", ["github.com", "github"]),
    ("news.ycombinator.com", ["hacker news", "news.ycombinator.com"]),
    ("reddit.com", ["reddit.com", "reddit"]),
    ("youtube.com", ["youtube.com", "youtube"]),
    ("wikipedia.org", ["wikipedia.org", "wikipedia"]),
    ("archlinux.org", ["archlinux.org", "arch linux dot org"]),
    ("omarchy.org", ["omarchy.org"]),
    ("huggingface.co", ["huggingface.co", "hugging face"]),
    ("x.com", ["x.com"]),
    ("docs.python.org", ["docs.python.org"]),
]

URLS_EVAL = [
    ("kernel.org", ["kernel.org"]),
    ("lwn.net", ["lwn.net"]),
    ("lobste.rs", ["lobste.rs"]),
    ("stackoverflow.com", ["stackoverflow.com"]),
    ("crates.io", ["crates.io"]),
    ("phoronix.com", ["phoronix.com"]),
]

SEARCH_QUERIES_TRAIN = [
    ("google", "linux kernel 7.5 release notes"),
    ("google", "best mechanical keyboard switches"),
    ("google", "how to make cold brew coffee"),
    ("google", "arch linux pipewire latency"),
    ("google", "snapdragon 8 gen 2 specs"),
    ("google", "weather in seattle this weekend"),
    ("google", "hyprland window rules documentation"),
    ("google", "sourdough hydration ratio"),
    ("youtube", "hyprland ricing tutorial"),
    ("youtube", "lofi hip hop beats"),
    ("youtube", "neovim lua configuration guide"),
    ("youtube", "retro handheld emulation review"),
    ("youtube", "rust async programming explained"),
    ("youtube", "pour over coffee technique"),
    ("github", "ggml-org llama.cpp"),
    ("github", "omacom omarchy"),
    ("github", "hyprwm hyprland"),
    ("github", "peteonrails voxtype"),
    ("github", "quickshell wayland"),
    ("github", "mesa freedreno turnip"),
]

SEARCH_QUERIES_EVAL = [
    ("google", "wayland fractional scaling status"),
    ("google", "cast iron skillet seasoning guide"),
    ("google", "qualcomm hexagon hvx intrinsics"),
    ("youtube", "linux audio pipewire deep dive"),
    ("youtube", "synthesizer ambient jam"),
    ("github", "torvalds linux"),
    ("github", "huggingface peft"),
    ("github", "astral-sh uv"),
]

NUM_WORDS = {
    5: "five", 10: "ten", 15: "fifteen", 20: "twenty", 25: "twenty five",
    30: "thirty", 35: "thirty five", 40: "forty", 45: "forty five",
    50: "fifty", 60: "sixty", 65: "sixty five", 70: "seventy", 75: "seventy five",
    80: "eighty", 85: "eighty five", 90: "ninety", 100: "one hundred",
}

WS_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
}

AUDIO_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    "mute": (
        ["mute", "mute audio", "mute the sound", "silence the volume", "turn off the sound", "shut off the audio", "can you mute this", "please mute my speakers", "no sound please", "mute everything", "kill the audio", "cut the sound", "turn sound off", "silence speakers"],
        ["cut the audio", "silence everything", "kill the sound right now"],
    ),
    "unmute": (
        ["unmute", "unmute audio", "turn the sound back on", "bring the audio back", "unmute my speakers", "restore sound", "can you unmute", "take audio off mute", "turn mute off", "stop muting", "undo mute", "turn sound on again", "re-enable audio", "enable sound again"],
        ["let the audio play again", "take it off mute", "sound back on please"],
    ),
    "up": (
        ["volume up", "turn it up", "turn the volume up", "make it louder", "louder please", "crank it up", "boost the audio", "a little louder", "raise the volume", "can you make this louder", "bump the sound up"],
        ["i can barely hear this turn it up", "push the volume higher", "give me more volume"],
    ),
    "down": (
        ["volume down", "turn it down", "turn the volume down", "make it quieter", "quieter please", "lower the volume", "a bit quieter", "too loud turn it down", "soften the audio", "can you turn this down a notch", "drop the volume"],
        ["way too loud bring it down", "ease back on the volume", "tone down the sound a little"],
    ),
}

DISPLAY_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    "up": (
        ["brightness up", "brighten the screen", "make the screen brighter", "turn up brightness", "raise display brightness", "too dark brighten it", "boost screen brightness", "can you make it brighter", "bump brightness up"],
        ["i can't see the display brighten it", "push screen brightness higher", "more backlight please"],
    ),
    "down": (
        ["brightness down", "dim the screen", "make it dimmer", "turn down brightness", "lower display brightness", "too bright dim it", "reduce screen brightness", "can you dim the display a bit", "drop brightness"],
        ["this screen is blinding me dim it", "ease down the backlight", "tone down the display brightness"],
    ),
    "nightlight": (
        ["toggle night light", "turn on night light", "turn off night light", "enable blue light filter", "warm up the screen", "nightlight", "switch night light", "my eyes hurt turn on night light", "toggle warm display", "turn on night shift", "enable warm color temperature", "amber screen filter", "toggle eye comfort mode"],
        ["flip the blue light filter", "toggle warm screen mode", "switch on nightlight please"],
    ),
}

MEDIA_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    "play_pause": (
        ["pause", "play", "pause music", "resume playback", "pause the song", "play pause", "unpause the music", "pause this video", "resume music"],
        ["toggle playback", "hold the music for a sec", "hit play again"],
    ),
    "next": (
        ["next song", "skip track", "skip this song", "next track", "play the next one", "skip ahead", "can you skip this"],
        ["jump to the next track", "pass on this song", "move to the next song"],
    ),
    "previous": (
        ["previous song", "go back a track", "previous track", "play the last song", "replay previous song", "back a song"],
        ["rewind to the prior track", "go back to what was just playing"],
    ),
    "stop": (
        ["stop playback", "stop the music", "stop playing media", "stop audio playback"],
        ["halt media playback", "completely stop the music"],
    ),
    "status": (
        ["what song is playing", "what's playing right now", "current track", "who sings this", "what's this song", "media status"],
        ["tell me the name of this track", "what music is currently on"],
    ),
}

WINDOW_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    "close": (
        ["close this window", "close window", "close this app", "kill active window", "shut this window", "get rid of this window", "can you close this"],
        ["dismiss the focused window", "close the current window please"],
    ),
    "fullscreen": (
        ["fullscreen", "make this fullscreen", "go full screen", "exit fullscreen", "toggle fullscreen", "no fullscreen", "maximize fullscreen"],
        ["blow this window up to full screen", "leave full screen mode"],
    ),
    "float": (
        ["float this window", "toggle floating", "make it floating", "unfloat this window", "tile this window back", "float window"],
        ["pop this window out into floating mode", "switch floating state"],
    ),
    "toggle_split": (
        ["toggle split", "flip the split", "switch split direction", "horizontal split", "vertical split", "rotate split"],
        ["change the tiling split orientation", "invert the window split"],
    ),
    "center": (
        ["center this window", "center window", "put the window in the middle", "center it"],
        ["align this floating window to the center", "move window to screen center"],
    ),
    "focus_left": (
        ["focus left", "go to the window on the left", "switch to left window", "move focus left", "focus the left pane", "select left tile"],
        ["select the pane to my left", "jump focus left"],
    ),
    "focus_right": (
        ["focus right", "go to the window on the right", "switch to right window", "move focus right", "focus the right pane", "select right tile"],
        ["select the pane to my right", "jump focus right"],
    ),
    "focus_up": (
        ["focus up", "go to the top window", "move focus up", "switch to upper window", "focus the upper pane", "select tile above"],
        ["select the pane above", "jump focus upward"],
    ),
    "focus_down": (
        ["focus down", "go to the bottom window", "move focus down", "switch to lower window", "focus the lower pane", "select tile below", "focus pane underneath"],
        ["select the pane below", "jump focus downward"],
    ),
    "swap_left": (
        ["swap left", "swap window left", "move this pane left", "swap with the left window"],
        ["trade places with the left pane", "shift this window leftward"],
    ),
    "swap_right": (
        ["swap right", "swap window right", "move this pane right", "swap with the right window"],
        ["trade places with the right pane", "shift this window rightward"],
    ),
}

DESKTOP_PHRASES: dict[str, tuple[list[str], list[str]]] = {
    "screenshot": (
        ["take a screenshot", "screenshot", "capture my screen", "snap a screenshot", "grab a screenshot", "save screenshot", "screen grab please", "capture a still image of the screen", "take a screen snap", "snap the display"],
        ["save a screen capture", "take a quick screen grab"],
    ),
    "screenrecord": (
        ["record my screen", "start screen recording", "stop screen recording", "screenrecord", "capture video of my screen", "record display video", "toggle screen recorder", "film my screen"],
        ["toggle screen video recording", "begin recording the display"],
    ),
    "color_picker": (
        ["open color picker", "pick a color", "grab a hex color", "eyedropper tool", "color picker", "sample a screen color", "hex color dropper", "get the color under my cursor", "identify a pixel color", "color eyedropper"],
        ["sample a pixel color from the screen", "launch the hex color dropper"],
    ),
    "lock": (
        ["lock screen", "lock the computer", "lock my desktop", "lock it up", "lock the portal", "lock my session", "put on the lock screen", "lock this device"],
        ["engage the lock screen", "secure and lock my session"],
    ),
    "screensaver": (
        ["start screensaver", "launch the screensaver", "screensaver", "turn on screensaver", "start the screen saver", "run screen saver", "activate screensaver", "show the screensaver"],
        ["kick off the screen saver", "put up the screensaver"],
    ),
    "battery": (
        ["how's my battery", "battery level", "check battery", "how much battery is left", "what's my charge", "am I plugged in", "battery percentage", "how much charge is remaining", "how much power do I have left", "check battery status", "how's the juice looking"],
        ["tell me my remaining battery percentage", "how much juice do I have left"],
    ),
    "time": (
        ["what time is it", "tell me the time", "current time", "what's the time right now", "check the clock", "what does the clock say", "read me the current time", "time check"],
        ["give me the clock time", "do you have the time"],
    ),
    "date": (
        ["what's today's date", "what day is it", "tell me the date", "what's the date today", "what calendar day is today", "check today's date", "what date is it today", "what day of the week is it"],
        ["which day of the month is it", "give me today's calendar date"],
    ),
    "power_performance": (
        ["performance mode", "switch to performance power profile", "max performance mode", "turn on performance profile", "full performance mode", "high performance power"],
        ["set power profile to high performance", "give me full performance power mode"],
    ),
    "power_balanced": (
        ["balanced mode", "balanced power profile", "switch to balanced power", "normal power mode", "default power profile", "standard balanced power"],
        ["put power management back on balanced", "use balanced power profile"],
    ),
    "power_saver": (
        ["power saver mode", "battery saver", "turn on power saving", "eco power mode", "save battery mode", "low power profile", "conserve battery mode"],
        ["switch to low power battery saver profile", "enable power saver"],
    ),
    "toggle_idle": (
        ["toggle idle", "keep the screen awake", "stop the screen from sleeping", "caffeine mode", "disable idle sleep", "stay awake mode", "don't let the display sleep", "inhibit idle timeout", "keep display on", "block screen sleep"],
        ["prevent automatic screen sleep", "flip the idle inhibitor"],
    ),
    "toggle_dnd": (
        ["do not disturb", "turn on do not disturb", "toggle dnd", "silence notifications", "mute notifications", "pause notification popups", "stop showing notifications", "quiet mode for alerts", "disable notification popups", "turn off notification alerts"],
        ["enable do not disturb mode", "stop popping up notifications"],
    ),
    "toggle_bar": (
        ["toggle the bar", "hide the top bar", "show the status bar", "hide waybar", "toggle status bar", "hide the desktop bar", "show top panel bar", "toggle top bar"],
        ["collapse the top desktop bar", "bring the status bar back"],
    ),
    "toggle_animations": (
        ["toggle animations", "turn off animations", "disable window animations", "enable animations", "switch off compositor animations", "toggle desktop animations"],
        ["flip desktop compositor animations", "switch window animations off"],
    ),
    "clear_notifications": (
        ["clear notifications", "dismiss all notifications", "wipe notifications", "clear my alerts", "dismiss notification banners", "remove all notifications", "clear notification popups", "erase all alerts", "close all notifications"],
        ["get rid of all notification banners", "flush every notification"],
    ),
    "cancel_tasks": (
        ["cancel background tasks", "stop background jobs", "cancel what you're doing", "abort running tasks", "kill running background jobs", "stop all background tasks", "cancel pending tasks", "halt background work", "abort all agent jobs", "cancel running jobs"],
        ["kill all pending background tasks", "stop every background job"],
    ),
}

TIMER_LABELS_TRAIN = ["pasta", "coffee", "tea", "laundry", "break", "meeting", "oven", "pizza", "standup", "eggs", "stretching", "noodles"]
TIMER_LABELS_EVAL = ["soup", "bread", "rice", "workout", "call", "steeping"]

DICTATE_PHRASES_TRAIN = [
    "hello world",
    "I'll be there in five minutes",
    "sounds good to me let's ship it",
    "please review pull request 42 when you have a chance",
    "running late stuck in traffic",
    "meet at the coffee shop around three",
    "thanks for the quick turnaround",
    "looks great merging now",
    "can we reschedule to Thursday afternoon",
    "tested on hardware and everything passed",
    "don't forget to pick up milk and bread",
    "happy birthday hope you have a great day",
    "let me know once the build finishes",
    "on my way home now",
    "that fixed the crash completely",
]

DICTATE_PHRASES_EVAL = [
    "catching up after lunch",
    "pushing the final commit now",
    "see you at seven sharp",
    "the new kernel booted cleanly",
    "grabbing tacos on the way back",
    "all unit tests are green",
]

SEE_SCREEN_TRAIN = [
    "what's on my screen",
    "describe my screen",
    "can you see my screen",
    "read this error message for me",
    "what does this popup say",
    "look at my screen and tell me what's wrong",
    "summarize what I'm looking at",
    "what window is open right now",
    "can you read the text on screen",
    "take a look at this chart on my screen",
    "what's this compiler error saying",
    "help me understand what's shown here",
    "what tab do I have open",
    "check what's displayed on my monitor",
    "is there anything wrong in this screenshot",
    "look at my desktop and explain this diagram",
    "look at the screen and explain what this table means",
    "look at my monitor and tell me what this plot shows",
    "explain the error visible on my screen",
    "can you inspect my desktop and describe this figure",
]

SEE_SCREEN_EVAL = [
    "inspect what's currently visible on my display",
    "tell me what this dialog box is asking",
    "can you look at the terminal output on screen",
    "what's happening in the active window right now",
    "read the warning banner showing on my screen",
    "look at my desktop and explain this graph",
]

QUICK_REPLIES_TRAIN = [
    ("hey", "Hey! How can I help?"),
    ("hi", "Hi! What can I do for you?"),
    ("hello", "Hello! Ready when you are."),
    ("hello omarchy", "Hello! How can I help?"),
    ("good morning", "Good morning!"),
    ("good afternoon", "Good afternoon!"),
    ("good evening", "Good evening!"),
    ("good night", "Good night!"),
    ("thanks", "You're welcome!"),
    ("thank you", "Happy to help!"),
    ("thanks omarchy", "Anytime!"),
    ("appreciate it", "Glad to help!"),
    ("cheers", "Cheers!"),
    ("can you hear me", "Loud and clear!"),
    ("are you there", "Yes, I'm right here."),
    ("you there", "Yep, listening."),
    ("testing", "I can hear you clearly."),
    ("test", "Loud and clear."),
    ("how are you", "Doing great, ready to help!"),
    ("what's up", "All good here! What do you need?"),
    ("who are you", "I'm Omarchy, your desktop voice assistant."),
    ("what can you do", "I can control your desktop, open apps, check the screen, or hand complex tasks to your agent."),
    ("bye", "See you later!"),
    ("goodbye", "Goodbye!"),
    ("see you", "See you soon!"),
    ("what's 7 times 8", "56."),
    ("what is 12 plus 19", "31."),
    ("what's 144 divided by 12", "12."),
    ("what is 45 minus 18", "27."),
    ("what's 9 times 9", "81."),
    ("what is 250 plus 75", "325."),
]

QUICK_REPLIES_EVAL = [
    ("hey there", "Hey! How can I help?"),
    ("good morning omarchy", "Good morning!"),
    ("thank you so much", "You're welcome!"),
    ("testing testing", "Loud and clear!"),
    ("are you listening", "Yes, I'm listening."),
    ("what's 15 times 4", "60."),
    ("what is 96 divided by 8", "12."),
    ("what's 33 plus 17", "50."),
]

# General knowledge, explanations, opinions, creative writing, follow-ups -> escalate(target="local")
ESCALATE_LOCAL_TRAIN = [
    "why is the sky blue",
    "explain how transformers work in machine learning",
    "how does Qualcomm Hexagon HVX vector processing work",
    "what's the difference between TCP and UDP",
    "who won the 1998 world cup",
    "give me three quick dinner ideas with chicken and rice",
    "write me a short thank you note for a coworker",
    "what's a good way to learn Rust coming from Python",
    "tell me a short joke",
    "explain what a LoRA adapter is in plain English",
    "why do cats purr",
    "what's the capital of Portugal",
    "how many calories are in an avocado",
    "compare Vulkan and OpenGL briefly",
    "what is the best temperature to brew green tea",
    "help me brainstorm names for a handheld Linux project",
    "what does idempotent mean in software engineering",
    "summarize the plot of Dune in two sentences",
    "why do airplanes leave contrails",
    "what type of wood is best for a cutting board",
    "write a haiku about handheld gaming",
    "what's the difference between Btrfs and ext4",
    "how does active noise cancellation work",
    "is coffee technically a fruit",
    "explain what zero copy DMA means",
    "what are some good stretches for wrist strain",
    "how do lithium ion batteries degrade over time",
    "what's a fun fact about octopuses",
    "how far away is the moon in miles",
    "what does a Wayland compositor actually do",
    "give me a motivational pep talk",
    "why does ice float on water",
    "what is the difference between a mutex and a semaphore",
    "how long should I rest a steak after searing",
    "what type of license is Apache 2.0",
    "explain how quantized GGUF models save memory",
    "what's the weather usually like in Lisbon in October",
    "who invented the Linux kernel",
    "what are the main pros and cons of Wayland over X11",
    "draft a polite message declining a meeting invite",
    "how does systemd socket activation work",
    "what makes sourdough bread tangy",
    "explain the difference between FP16 and BF16",
    "what is a good beginner soldering iron",
    "why do we get brain freeze from ice cream",
    "that makes sense tell me more",
    "interesting can you give an example",
    "could you simplify that explanation",
    "what's another option besides that",
    "never mind just tell me a fun fact",
    # Hard negatives that contain words like "theme", "type", "window", "volume", "screen", "battery", "timer", "open"
    "what type of cheese goes best on French onion soup",
    "what is the main theme of The Great Gatsby",
    "how do I calculate the volume of a cylinder",
    "what is a sliding window algorithm",
    "explain what a watchdog timer does in embedded systems",
    "why do OLED screens suffer from burn in",
    "how does solid state battery chemistry differ from lithium ion",
    "what is the open closed principle in object oriented design",
    "write a short story about a lighthouse keeper",
    "write a limerick about compiling kernels",
]

ESCALATE_LOCAL_EVAL = [
    "why does the ocean look blue",
    "explain how speculative decoding speeds up inference",
    "what is the difference between a process and a thread",
    "suggest a quick vegetarian lunch I can make in ten minutes",
    "write a friendly two sentence birthday message",
    "what type of coffee bean has the most caffeine",
    "what is the central theme of Mary Shelley's Frankenstein",
    "how do you compute the volume of a sphere",
    "explain TCP congestion window scaling",
    "why do mechanical switches have different actuation forces",
    "how does a heat pump work in freezing weather",
    "what does a kernel device tree describe on ARM",
    "compare Q4_0 and Q8_0 quantization trade offs",
    "who wrote The Hitchhiker's Guide to the Galaxy",
    "tell me something interesting about Saturn's rings",
    "can you break that down a little simpler",
    "give me one more example of that",
    "write a short poem about rain on a windowpane",
]

# Coding, repos, git, PRs, CI, shell, files, debugging, deployments, emails, todos -> escalate(target="agent")
ESCALATE_AGENT_TRAIN = [
    "check git status in my portal repo",
    "run the unit tests in llama.cpp",
    "see if my pull request passed CI",
    "open a PR for the warm claude branch",
    "find where voice.json is loaded in omarchy",
    "fix the compiler warning in conv-transpose-1d-ops.c",
    "deploy the updated proxy to the portal over ssh",
    "check disk space on the portal",
    "inspect the systemd journal for voxtype errors",
    "search the codebase for ROUTER_TOOLS",
    "diff my current branch against main",
    "check my unread emails and summarize anything urgent",
    "add buy thermal paste to my todo list",
    "rebase my omarchy branch on upstream quattro",
    "show me the last five git commits",
    "check if any GitHub notifications came in on my PRs",
    "benchmark kokoro tts on the portal and print the latency",
    "fix the type error in brain.py",
    "grep for fastrpc_mmap across the linux tree",
    "check which systemd user services are currently running",
    "restart the kokoro hexagon service on odin2",
    "read my README and check for broken links",
    "create a new branch called feat-voice-router",
    "check memory usage of voice-lite on the portal",
    "debug why the build failed in CI",
    "list all open issues on omarchy-odin2-portal",
    "clean up unused temporary files in scratchpad",
    "check my calendar for tomorrow's meetings",
    "audit the repository before we commit",
    "install pytest in my scratch virtual environment",
    "check if llama-server is listening on port 8574",
    "summarize the comments on PR 24949",
    "update docs/repositories.md with the new fork",
    "write a unit test for the fallback path",
    "check dmesg for any GPU or FastRPC warnings",
    "compare the installed hash of odin-voice-stt-proxy with git",
    "push my latest commit to origin",
    "check if any competing PR exists on llama.cpp for conv transpose",
    "find all TODO comments in native/voice",
    "log into my dashboard and check the deployment status",
]

ESCALATE_AGENT_EVAL = [
    "check whether my latest GitHub Actions run succeeded",
    "run git log on the portal repository",
    "search my project files for the audio timeout constant",
    "fix the syntax error in my python training script",
    "ssh to odin2 and inspect journalctl for errors",
    "check if there are new review comments on PR 36003",
    "add a regression test to test_voice_stt_proxy.py",
    "check how much free RAM is left on the portal right now",
    "stage and commit my changes in luddite-voice-router",
    "find which process is holding port 8088",
    "summarize my unread inbox messages from today",
    "update my task list with the HuggingFace upload step",
    "debug the failing assertion in voice-test.sh",
    "check the git diff in omarchy-warm-claude",
    "restart odin-voice-stt-proxy and verify /health",
]

POLITE_PREFIXES_TRAIN = ["", "", "", "hey ", "um ", "please ", "can you ", "could you ", "hey omarchy ", "uh "]
POLITE_PREFIXES_EVAL = ["", "", "would you mind ", "mind ", "hey can you please "]


def make_example(
    user_text: str,
    tool_name: str,
    tool_args: dict[str, Any],
    *,
    history: list[dict[str, str]] | None = None,
    category: str = "",
) -> dict[str, Any]:
    validate_tool_call(tool_name, tool_args)
    messages: list[dict[str, Any]] = [{"role": "system", "content": ROUTER_SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_text})
    return {
        "messages": messages,
        "tool_name": tool_name,
        "tool_args": tool_args,
        "category": category or tool_name,
    }


def apply_voice_noise(text: str, rng: random.Random) -> str:
    s = text.strip()
    r = rng.random()
    if r < 0.35:
        s = s.lower()
    elif r < 0.85 and s:
        s = s[0].upper() + s[1:]
    p = rng.random()
    if p < 0.45 and not s.endswith((".", "?", "!")):
        s += "."
    elif p < 0.60 and not s.endswith((".", "?", "!")):
        s += "?"
    elif p < 0.72 and s.endswith((".", "?")):
        s = s[:-1]
    return s


THEME_STT_ALIASES_TRAIN: dict[str, list[str]] = {
    "gruvbox": ["grubbox"],
    "matte-black": ["matt black", "mat black"],
    "lumon": ["lumen"],
    "ethereal": ["etherial"],
}

PRIOR_TURNS_POOL: list[list[dict[str, str]]] = [
    [{"role": "user", "content": "Open Firefox."}, {"role": "assistant", "content": "Opening Firefox."}],
    [{"role": "user", "content": "Open Steam."}, {"role": "assistant", "content": "Opening Steam."}],
    [{"role": "user", "content": "Open a terminal."}, {"role": "assistant", "content": "Opening terminal."}],
    [{"role": "user", "content": "Navigate to weather.com."}, {"role": "assistant", "content": "Opening weather.com."}],
    [{"role": "user", "content": "Show me Hacker News."}, {"role": "assistant", "content": "Opening news.ycombinator.com."}],
    [{"role": "user", "content": "Switch to Rose Pine."}, {"role": "assistant", "content": "Switching theme to Rose Pine."}],
    [{"role": "user", "content": "Switch to Matte Black."}, {"role": "assistant", "content": "Switching theme to Matte Black."}],
    [{"role": "user", "content": "Switch to Lumon."}, {"role": "assistant", "content": "Switching theme to Lumon."}],
    [{"role": "user", "content": "Switch to Tokyo Night."}, {"role": "assistant", "content": "Switching theme to Tokyo Night."}],
    [{"role": "user", "content": "Next background."}, {"role": "assistant", "content": "Switching background."}],
    [{"role": "user", "content": "Turn the volume down."}, {"role": "assistant", "content": "Turned volume down."}],
    [{"role": "user", "content": "Half volume."}, {"role": "assistant", "content": "Volume set to 50 percent."}],
    [{"role": "user", "content": "Brightness up."}, {"role": "assistant", "content": "Turned brightness up."}],
    [{"role": "user", "content": "Type hello world."}, {"role": "assistant", "content": "Typed."}],
    [{"role": "user", "content": "Close."}, {"role": "assistant", "content": "Closed the window."}],
    [{"role": "user", "content": "How's my battery?"}, {"role": "assistant", "content": "Battery is at 93%."}],
    [{"role": "user", "content": "Pause the music."}, {"role": "assistant", "content": "Toggled playback."}],
    [{"role": "user", "content": "Open Bluetooth."}, {"role": "assistant", "content": "Opening Bluetooth."}],
    [{"role": "user", "content": "Make this fullscreen."}, {"role": "assistant", "content": "Full screen."}],
    [{"role": "user", "content": "Open something."}, {"role": "assistant", "content": "Sorry, could you say that again?"}],
    [{"role": "user", "content": "Cancel."}, {"role": "assistant", "content": "I cancelled the command."}],
    [{"role": "user", "content": "Launch Battlefield."}, {"role": "assistant", "content": "Battlefield isn't installed on this machine."}],
]


def _maybe_add_unrelated_history(
    row: dict[str, Any], rng: random.Random, prob: float = 0.38
) -> dict[str, Any]:
    """Prepend 1-2 unrelated prior session turns so the router stays un-sticky."""
    if len(row["messages"]) > 2 or rng.random() >= prob:
        return row
    n_turns = 2 if rng.random() < 0.35 else 1
    hist: list[dict[str, str]] = []
    for turn in rng.sample(PRIOR_TURNS_POOL, n_turns):
        hist.extend(turn)
    return {
        **row,
        "messages": [row["messages"][0], *hist, row["messages"][-1]],
    }


def build_train(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 1. set_theme (casual + direct + wallpaper)
    theme_templates = [
        "put on {spoken}",
        "let's try {spoken}",
        "can we use {spoken}",
        "switch over to {spoken}",
        "use the {spoken} theme",
        "give me {spoken}",
        "how about {spoken} theme",
        "change my colors to {spoken}",
        "make the desktop look like {spoken}",
        "set theme to {spoken}",
        "switch to {spoken} please",
        "I want {spoken} theme",
        "apply {spoken}",
        "load {spoken} theme",
    ]
    for canon, aliases in THEMES:
        all_aliases = list(aliases) + THEME_STT_ALIASES_TRAIN.get(canon, [])
        for _ in range(15):
            spoken = rng.choice(all_aliases)
            tmpl = rng.choice(theme_templates)
            pref = rng.choice(POLITE_PREFIXES_TRAIN)
            q = apply_voice_noise(pref + tmpl.format(spoken=spoken), rng)
            rows.append(make_example(q, "set_theme", {"theme": canon}))
        # Bare theme-name follow-ups after a theme switch (e.g. "Nord?", "Jade horse.")
        for _ in range(3):
            t_prev, a_prev = rng.choice([t for t in THEMES if t[0] != canon])
            hist = [
                {"role": "user", "content": f"Switch to {rng.choice(a_prev)}."},
                {"role": "assistant", "content": f"Switching theme to {t_prev}."},
            ]
            spoken = rng.choice(all_aliases)
            q = apply_voice_noise(rng.choice(["", "now ", "and now ", "and "]) + spoken, rng)
            rows.append(make_example(q, "set_theme", {"theme": canon}, history=hist, category="multiturn"))

    bg_phrases = [
        "next wallpaper", "change the wallpaper", "new background", "switch background",
        "cycle wallpaper", "different wallpaper please", "give me another background",
        "next background image", "swap the wallpaper", "refresh my wallpaper",
        "can we change the background", "try a different desktop background",
        "fresh wallpaper", "switch to another wallpaper", "different desktop background",
    ]
    for p in bg_phrases:
        for _ in range(6):
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + p, rng)
            rows.append(make_example(q, "set_theme", {"theme": "next_background"}, category="set_theme_bg"))

    # 2. open_app
    app_templates = [
        "open {spoken}",
        "launch {spoken}",
        "pull up {spoken}",
        "fire up {spoken}",
        "bring up {spoken}",
        "pop open {spoken}",
        "start {spoken}",
        "can you open {spoken}",
        "I need {spoken} open",
        "let's open {spoken}",
        "bring {spoken} up",
        "bring {spoken} on screen",
        "show me {spoken}",
        "run {spoken}",
        "boot up {spoken}",
        "load up {spoken}",
        "put {spoken} up on screen",
        "get {spoken} going",
    ]
    for canon, aliases in APPS_TRAIN:
        for _ in range(14):
            spoken = rng.choice(aliases)
            tmpl = rng.choice(app_templates)
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + tmpl.format(spoken=spoken), rng)
            rows.append(make_example(q, "open_app", {"name": canon}))

    # 3. open_panel
    for panel, (train_ps, _) in PANELS.items():
        for _ in range(38):
            p = rng.choice(train_ps)
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + p, rng)
            rows.append(make_example(q, "open_panel", {"panel": panel}))

    # 4. open_url
    url_templates = [
        "go to {spoken}", "open {spoken} in the browser", "visit {spoken}",
        "pull up {spoken}", "take me to {spoken}", "open website {spoken}",
    ]
    url_priv_templates = [
        "open {spoken} in private mode", "open {spoken} incognito",
        "go to {spoken} privately", "launch {spoken} in a private window",
    ]
    for canon, aliases in URLS_TRAIN:
        for _ in range(18):
            spoken = rng.choice(aliases)
            if rng.random() < 0.35:
                q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(url_priv_templates).format(spoken=spoken), rng)
                rows.append(make_example(q, "open_url", {"url": canon, "private": True}))
            else:
                q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(url_templates).format(spoken=spoken), rng)
                rows.append(make_example(q, "open_url", {"url": canon}))

    # 5. web_search
    search_templates = {
        "google": ["search google for {q}", "google {q}", "look up {q} on google", "search the web for {q}", "web search {q}"],
        "youtube": ["search youtube for {q}", "look up {q} on youtube", "find videos about {q} on youtube", "youtube search {q}"],
        "github": ["search github for {q}", "look up {q} on github", "find {q} on github", "github search {q}"],
    }
    for eng, query in SEARCH_QUERIES_TRAIN:
        for _ in range(14):
            tmpl = rng.choice(search_templates[eng])
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + tmpl.format(q=query), rng)
            rows.append(make_example(q, "web_search", {"query": query, "engine": eng}))

    # 6. adjust_audio
    for act, (train_ps, _) in AUDIO_PHRASES.items():
        for _ in range(60):
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(train_ps), rng)
            rows.append(make_example(q, "adjust_audio", {"action": act}))
    audio_set_tmpls = [
        "set volume to {v}", "volume {v} percent", "put the audio at {v}",
        "make the volume {v}%", "audio to {v} percent", "bring volume to {v}",
    ]
    for _ in range(160):
        val = rng.choice(list(NUM_WORDS.keys()) + [0, 12, 33, 42, 55, 68, 77, 88, 95])
        v_str = NUM_WORDS[val] if (val in NUM_WORDS and rng.random() < 0.45) else str(val)
        q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(audio_set_tmpls).format(v=v_str), rng)
        rows.append(make_example(q, "adjust_audio", {"action": "set", "value": val}))
    # Named volume levels (max / full / half) and explicit step deltas
    for phrase, val in [
        ("max volume", 100), ("set the volume to max", 100), ("full volume", 100),
        ("turn volume all the way up", 100), ("turn it all the way back up", 100),
        ("max volume all the way up", 100), ("volume to one hundred percent", 100),
        ("half volume", 50), ("set volume to half", 50), ("volume halfway", 50),
    ]:
        for _ in range(8):
            q = apply_voice_noise(rng.choice(["", "actually ", "please "]) + phrase, rng)
            rows.append(make_example(q, "adjust_audio", {"action": "set", "value": val}))
    for act, tmpls in [
        ("down", ["turn the volume down {v}%", "down {v} percent", "down another {v}%", "lower volume by {v} percent"]),
        ("up", ["turn the volume up {v}%", "up {v} percent", "up another {v}%", "raise volume by {v} percent"]),
    ]:
        for _ in range(28):
            val = rng.choice([5, 10, 15, 20, 25])
            q = apply_voice_noise(rng.choice(tmpls).format(v=val), rng)
            rows.append(make_example(q, "adjust_audio", {"action": act, "value": val}))

    # 7. adjust_display
    for act, (train_ps, _) in DISPLAY_PHRASES.items():
        for _ in range(75):
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(train_ps), rng)
            rows.append(make_example(q, "adjust_display", {"action": act}))
    disp_set_tmpls = [
        "set brightness to {v}", "screen brightness {v} percent", "display brightness to {v}%",
        "put brightness at {v}", "make the screen {v} percent bright",
    ]
    for _ in range(140):
        val = rng.choice([v for v in NUM_WORDS if v >= 5] + [1, 18, 37, 62, 83, 95])
        v_str = NUM_WORDS[val] if (val in NUM_WORDS and rng.random() < 0.45) else str(val)
        q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(disp_set_tmpls).format(v=v_str), rng)
        rows.append(make_example(q, "adjust_display", {"action": "set", "value": val}))

    # 8. media_control
    for act, (train_ps, _) in MEDIA_PHRASES.items():
        for _ in range(60):
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(train_ps), rng)
            rows.append(make_example(q, "media_control", {"action": act}))

    # 9. window_action
    for act, (train_ps, _) in WINDOW_PHRASES.items():
        extra = ["close", "close it", "close that", "shut it", "close active window", "close current window"] if act == "close" else []
        pool = list(train_ps) + extra
        n_rep = 70 if act == "close" else 30
        for _ in range(n_rep):
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(pool), rng)
            rows.append(make_example(q, "window_action", {"action": act}))
    move_ws_tmpls = [
        "move this window to workspace {w}", "send this window to desktop {w}",
        "throw this app onto workspace {w}", "put this window on workspace {w}",
        "move active window to workspace {w}",
    ]
    for _ in range(100):
        ws = rng.randint(1, 10)
        w_str = WS_WORDS[ws] if rng.random() < 0.45 else str(ws)
        q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(move_ws_tmpls).format(w=w_str), rng)
        rows.append(make_example(q, "window_action", {"action": "move_workspace", "workspace": ws}))

    # 10. switch_workspace
    ws_tmpls = [
        "switch to workspace {w}", "go to workspace {w}", "jump to desktop {w}",
        "workspace {w}", "take me to workspace {w}", "hop over to workspace {w}",
    ]
    for _ in range(180):
        ws = rng.randint(1, 10)
        w_str = WS_WORDS[ws] if rng.random() < 0.45 else str(ws)
        q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(ws_tmpls).format(w=w_str), rng)
        rows.append(make_example(q, "switch_workspace", {"target": str(ws)}))
    for target, phrases in [
        ("next", ["next workspace", "next desktop", "go right a workspace", "move to the next workspace", "forward one workspace"]),
        ("previous", ["previous workspace", "previous desktop", "go back a workspace", "last workspace", "left one workspace"]),
    ]:
        for _ in range(60):
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(phrases), rng)
            rows.append(make_example(q, "switch_workspace", {"target": target}))

    # 11. desktop_action (all 17 non-timer + set_timer)
    for act, (train_ps, _) in DESKTOP_PHRASES.items():
        for _ in range(42):
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(train_ps), rng)
            rows.append(make_example(q, "desktop_action", {"action": act}))
    timer_no_label = [
        "set a {m} minute timer", "start a timer for {m} minutes", "timer for {m} minutes",
        "remind me in {m} minutes", "countdown {m} minutes please", "give me a {m} minute timer",
    ]
    timer_with_label = [
        "set a {m} minute timer for {lbl}", "start a {m} minute {lbl} timer",
        "remind me in {m} minutes about {lbl}", "timer for {m} minutes labeled {lbl}",
    ]
    for _ in range(180):
        mins = rng.choice([1, 2, 3, 5, 7, 10, 12, 15, 20, 25, 30, 45, 60])
        m_str = NUM_WORDS[mins] if (mins in NUM_WORDS and rng.random() < 0.45) else str(mins)
        if rng.random() < 0.55:
            lbl = rng.choice(TIMER_LABELS_TRAIN)
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(timer_with_label).format(m=m_str, lbl=lbl), rng)
            rows.append(make_example(q, "desktop_action", {"action": "set_timer", "minutes": mins, "label": lbl}))
        else:
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(timer_no_label).format(m=m_str), rng)
            rows.append(make_example(q, "desktop_action", {"action": "set_timer", "minutes": mins}))

    # 12. dictate_text
    dict_tmpls = [
        "dictate {txt}", "type {txt}", "type out {txt}", "dictate into the box {txt}",
        "write this into the window {txt}", "type literally {txt}",
    ]
    for txt in DICTATE_PHRASES_TRAIN:
        for _ in range(14):
            q = rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(dict_tmpls).format(txt=txt)
            rows.append(make_example(q.strip(), "dictate_text", {"text": txt}))

    # 13. see_screen
    for p in SEE_SCREEN_TRAIN:
        for _ in range(16):
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + p, rng)
            rows.append(make_example(q, "see_screen", {"question": p}))

    # 14. quick_reply
    for q_base, ans in QUICK_REPLIES_TRAIN:
        for _ in range(9):
            q = apply_voice_noise(q_base, rng)
            rows.append(make_example(q, "quick_reply", {"text": ans}))

    # 15. escalate(local) — heavily weighted to prevent false-positive side-effects!
    for p in ESCALATE_LOCAL_TRAIN:
        for _ in range(14):
            q = apply_voice_noise(rng.choice(["", "", "hey ", "can you ", "tell me "]) + p if not p.startswith(("can ", "what", "why", "who", "how", "is ", "that ", "never ")) else p, rng)
            rows.append(make_example(q, "escalate", {"target": "local"}, category="escalate_local"))

    # 16. escalate(agent) — dev/repo/ops + unsupported desktop/app/service/UI actions!
    for p in ESCALATE_AGENT_TRAIN:
        for _ in range(14):
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + p, rng)
            rows.append(make_example(q, "escalate", {"target": "agent"}, category="escalate_agent"))

    # 16b. Named-app close/quit/kill -> escalate(agent) (never blindly killactive!)
    close_named_tmpls = [
        "close {app}", "quit {app}", "kill {app}", "exit {app}",
        "shut down {app}", "stop {app}", "close the {app} window",
    ]
    close_named_apps = [
        "Firefox", "Spotify", "Discord", "Steam", "Obsidian", "VS Code",
        "Signal", "Telegram", "Docker", "OBS", "MPV", "Zed", "Ghostty",
        "Krita", "Zoom", "Element", "RetroArch", "Bitwarden",
    ]
    for app in close_named_apps:
        for _ in range(7):
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + rng.choice(close_named_tmpls).format(app=app), rng)
            rows.append(make_example(q, "escalate", {"target": "agent"}, category="escalate_agent"))

    # 16c. Terminal command execution, UI navigation/scroll/select, compound tasks, status queries, services/plugins -> escalate(agent)
    unsupported_agent_phrases = [
        # Terminal command execution (including "type X and execute / press enter")
        "execute the ls command", "execute the btop command", "run btop in the terminal",
        "run htop in the open terminal", "type btop and execute it", "type ls and press enter",
        "type the command top and then execute it", "enter the command df -h and run it",
        "type neofetch then press enter", "run git status inside the open terminal",
        "enter the btop command and execute it", "execute uname -a in the terminal window",
        "type journalctl and hit enter", "run fastfetch in the terminal",
        # UI navigation / scrolling / clicking / selecting / pasting / undo / deleting typed text
        "scroll down", "scroll up", "scroll down a bit", "scroll back to the top",
        "page down", "page up", "press enter", "hit escape", "press tab",
        "click the play button", "click on the first link", "select the second item in the window",
        "go down until you highlight the jazz channel", "in the open window scroll down to the settings",
        "switch to the lofi channel in cliamp", "select the rock station in the music player",
        "paste it into the open window", "paste the poem into the editor",
        "remove that typed text", "delete what you just typed", "clear the text I just dictated",
        "undo what you just typed", "backspace that last line", "remove that",
        # Compound multi-step commands
        "open a text editor and write a poem", "open Obsidian and create a daily note",
        "open a terminal and run btop", "open Firefox and sign into GitHub",
        "play some jazz in cliamp on the ambient channel", "open Spotify and start my workout playlist",
        "open the browser and download the latest ISO", "switch theme to Nord and take a screenshot",
        # Unsupported OS/device status queries
        "what's the current volume", "what is the current volume level",
        "how loud is my volume right now", "check my current speaker volume",
        "what's my current brightness level", "what brightness percentage am I on",
        "which theme am I currently using", "what theme is active right now",
        "what's my CPU temperature right now", "how much RAM is free right now",
        # Services & custom hardware plugins
        "restart the shell", "reload hyprland", "restart waybar", "restart voxtype",
        "stop ollama", "restart the voice router service", "check if voxtype is running",
        "open the hardware plugin settings", "open the OSD for the portal hardware plugin",
        "open the controller overlay settings", "toggle the fan curve overlay",
    ]
    for p in unsupported_agent_phrases:
        for _ in range(7):
            q = apply_voice_noise(rng.choice(POLITE_PREFIXES_TRAIN) + p, rng)
            rows.append(make_example(q, "escalate", {"target": "agent"}, category="escalate_agent"))

    # 16d. Ambient chatter, incomplete fragments, reactions & dictation meta-commentary -> escalate(local)
    ambient_and_meta_phrases = [
        # Incomplete fragments / reactions (must NEVER fire open_app/set_theme/open_url!)
        "no", "nope", "wait", "uh okay", "okay never mind", "never mind",
        "hold on a second", "launch", "open", "switch", "two sentences",
        "what else do we have", "hmm let me think", "oh wait", "never mind about that",
        # Ambient commentary / percentages / casual remarks (must NEVER trigger battery/screenshot/theme/url!)
        "not bad fifty degrees out today pretty chilly",
        "oh nice that looks really good",
        "we are getting dropped frames sixty percent",
        "the download is at forty five percent already",
        "hold on I need to grab a cup of coffee",
        "let me take a quick photo on my phone",
        "I really need to get outside and finish chores",
        "wow that song is so good",
        "that's way too bright outside today",
        # Meta-commentary mentioning "type" or "theme" or "volume" (must NEVER trigger dictate_text!)
        "I said type and it typed the whole sentence that's funny",
        "why did it type everything I said",
        "I guess type is a trigger keyword for dictation",
        "tell me a poem about this theme",
        "what do you think of this color palette",
        "I don't even know what website that was",
    ]
    for p in ambient_and_meta_phrases:
        for _ in range(10):
            q = apply_voice_noise(p, rng)
            rows.append(make_example(q, "escalate", {"target": "local"}, category="escalate_local"))

    # 17. Apply anti-sticky unrelated multi-turn history to ~38% of single-turn rows!
    rows = [_maybe_add_unrelated_history(r, rng, prob=0.38) for r in rows]

    # 18. Explicit multi-turn context examples (true follow-ups + targeted anti-sticky transitions)
    for _ in range(320):
        kind = rng.choice([
            "theme_follow", "ws_follow", "audio_follow", "local_follow", "agent_follow",
            "theme_to_bg", "vol_down_to_max", "open_to_close_active", "open_to_close_named",
            "tool_to_ambient",
        ])
        if kind == "theme_follow":
            t1, a1 = rng.choice(THEMES)
            t2, a2 = rng.choice([t for t in THEMES if t[0] != t1])
            hist = [
                {"role": "user", "content": f"Switch to {rng.choice(a1)}."},
                {"role": "assistant", "content": f"Switching theme to {t1}."},
            ]
            follow = apply_voice_noise(rng.choice([
                f"actually try {rng.choice(a2)} instead",
                f"hmm no let's go with {rng.choice(a2)}",
                f"try {rng.choice(a2)}",
                f"and now {rng.choice(a2)}",
            ]), rng)
            rows.append(make_example(follow, "set_theme", {"theme": t2}, history=hist, category="multiturn"))
        elif kind == "theme_to_bg":
            t1, a1 = rng.choice(THEMES)
            hist = [
                {"role": "user", "content": f"Switch to {rng.choice(a1)}."},
                {"role": "assistant", "content": f"Switching theme to {t1}."},
            ]
            follow = apply_voice_noise(rng.choice([
                "give me a fresh desktop wallpaper", "next wallpaper", "change the wallpaper",
                "switch the background image", "try another background",
            ]), rng)
            rows.append(make_example(follow, "set_theme", {"theme": "next_background"}, history=hist, category="multiturn"))
        elif kind == "ws_follow":
            w1 = rng.randint(1, 5)
            w2 = rng.randint(6, 10)
            hist = [
                {"role": "user", "content": f"Go to workspace {w1}."},
                {"role": "assistant", "content": f"Switched to workspace {w1}."},
            ]
            follow = rng.choice([f"actually {w2}", f"go to {w2} instead", "next one"])
            target = "next" if follow == "next one" else str(w2)
            rows.append(make_example(apply_voice_noise(follow, rng), "switch_workspace", {"target": target}, history=hist, category="multiturn"))
        elif kind == "audio_follow":
            hist = [
                {"role": "user", "content": "Turn it down."},
                {"role": "assistant", "content": "Turned volume down."},
            ]
            follow = apply_voice_noise(rng.choice(["a bit more", "still too loud", "a little quieter still"]), rng)
            rows.append(make_example(follow, "adjust_audio", {"action": "down"}, history=hist, category="multiturn"))
        elif kind == "vol_down_to_max":
            hist = [
                {"role": "user", "content": "Turn it down a notch."},
                {"role": "assistant", "content": "Turned volume down."},
            ]
            follow = apply_voice_noise(rng.choice([
                "actually turn it all the way back up", "max volume",
                "never mind full volume", "turn it all the way up",
            ]), rng)
            rows.append(make_example(follow, "adjust_audio", {"action": "set", "value": 100}, history=hist, category="multiturn"))
        elif kind == "open_to_close_active":
            app_name = rng.choice(["Firefox", "Steam", "terminal", "Spotify", "Discord"])
            hist = [
                {"role": "user", "content": f"Open {app_name}."},
                {"role": "assistant", "content": f"Opening {app_name}."},
            ]
            follow = apply_voice_noise(rng.choice(["close", "close it", "close this window", "close this app"]), rng)
            rows.append(make_example(follow, "window_action", {"action": "close"}, history=hist, category="multiturn"))
        elif kind == "open_to_close_named":
            app_name = rng.choice(["Firefox", "Steam", "Spotify", "Discord", "Obsidian"])
            hist = [
                {"role": "user", "content": f"Open {app_name}."},
                {"role": "assistant", "content": f"Opening {app_name}."},
            ]
            follow = apply_voice_noise(rng.choice([f"close {app_name}", f"quit {app_name}", f"kill {app_name}"]), rng)
            rows.append(make_example(follow, "escalate", {"target": "agent"}, history=hist, category="multiturn"))
        elif kind == "tool_to_ambient":
            hist = rng.choice(PRIOR_TURNS_POOL)
            follow = apply_voice_noise(rng.choice([
                "uh okay", "no", "nope", "not bad fifty degrees out",
                "oh cool I like that", "hold on a second", "never mind",
                "why did it do that", "that's pretty neat",
            ]), rng)
            rows.append(make_example(follow, "escalate", {"target": "local"}, history=hist, category="multiturn"))
        elif kind == "local_follow":
            hist = [
                {"role": "user", "content": "Explain how LoRA works."},
                {"role": "assistant", "content": "LoRA freezes the base weights and trains small low-rank matrices."},
            ]
            follow = apply_voice_noise(rng.choice([
                "what rank should I use", "does it slow down inference after merging",
                "can you give me an analogy", "how much VRAM does it save",
            ]), rng)
            rows.append(make_example(follow, "escalate", {"target": "local"}, history=hist, category="multiturn"))
        else:
            hist = [
                {"role": "user", "content": "Check git status in my portal repo."},
                {"role": "assistant", "content": "Working tree is clean on main."},
            ]
            follow = apply_voice_noise(rng.choice([
                "great now pull the latest commits", "also check the open PRs",
                "run the test suite too", "diff it against upstream",
            ]), rng)
            rows.append(make_example(follow, "escalate", {"target": "agent"}, history=hist, category="multiturn"))

    rng.shuffle(rows)
    return rows


def build_eval(rng: random.Random) -> list[dict[str, Any]]:
    """Strictly held-out phrasings & entities for honest generalization metrics."""
    rows: list[dict[str, Any]] = []

    eval_theme_tmpls = [
        "dress the desktop in {spoken}",
        "swap my color scheme over to {spoken}",
        "could we switch the vibe to {spoken}",
    ]
    for canon, aliases in THEMES[:14]:
        spoken = rng.choice(aliases)
        q = rng.choice(POLITE_PREFIXES_EVAL) + rng.choice(eval_theme_tmpls).format(spoken=spoken)
        rows.append(make_example(q.strip(), "set_theme", {"theme": canon}))
    for q in ["give me a fresh desktop wallpaper", "cycle to the next background", "rotate the wallpaper"]:
        rows.append(make_example(q, "set_theme", {"theme": "next_background"}, category="set_theme_bg"))

    eval_app_tmpls = ["kick off {spoken}", "spin up {spoken} for me", "bring {spoken} onto the screen"]
    for canon, aliases in APPS_EVAL:
        spoken = rng.choice(aliases)
        q = rng.choice(eval_app_tmpls).format(spoken=spoken)
        rows.append(make_example(q, "open_app", {"name": canon}))

    for panel, (_, eval_ps) in PANELS.items():
        for p in eval_ps:
            rows.append(make_example(p, "open_panel", {"panel": panel}))

    for canon, aliases in URLS_EVAL:
        rows.append(make_example(f"navigate my browser to {aliases[0]}", "open_url", {"url": canon}))
    rows.append(make_example("browse kernel.org in a private tab", "open_url", {"url": "kernel.org", "private": True}))
    rows.append(make_example("open lwn.net incognito please", "open_url", {"url": "lwn.net", "private": True}))

    for eng, query in SEARCH_QUERIES_EVAL:
        verb = {"google": "do a google search for", "youtube": "find youtube videos on", "github": "search public github for"}[eng]
        rows.append(make_example(f"{verb} {query}", "web_search", {"query": query, "engine": eng}))

    for act, (_, eval_ps) in AUDIO_PHRASES.items():
        for p in eval_ps:
            rows.append(make_example(p, "adjust_audio", {"action": act}))
    for val, s in [(20, "twenty"), (35, "35"), (60, "sixty"), (85, "85")]:
        rows.append(make_example(f"dial the speaker volume to {s} percent", "adjust_audio", {"action": "set", "value": val}))

    for act, (_, eval_ps) in DISPLAY_PHRASES.items():
        for p in eval_ps:
            rows.append(make_example(p, "adjust_display", {"action": act}))
    for val, s in [(25, "twenty five"), (50, "50"), (90, "ninety")]:
        rows.append(make_example(f"adjust backlight level to {s} percent", "adjust_display", {"action": "set", "value": val}))

    for act, (_, eval_ps) in MEDIA_PHRASES.items():
        for p in eval_ps:
            rows.append(make_example(p, "media_control", {"action": act}))

    for act, (_, eval_ps) in WINDOW_PHRASES.items():
        for p in eval_ps:
            rows.append(make_example(p, "window_action", {"action": act}))
    for ws, s in [(2, "two"), (5, "5"), (8, "eight")]:
        rows.append(make_example(f"relocate this active pane over to workspace {s}", "window_action", {"action": "move_workspace", "workspace": ws}))

    for target, q in [
        ("3", "take me over to desktop three"),
        ("7", "jump directly to workspace 7"),
        ("next", "slide over to the next desktop"),
        ("previous", "hop back to the prior workspace"),
    ]:
        rows.append(make_example(q, "switch_workspace", {"target": target}))

    for act, (_, eval_ps) in DESKTOP_PHRASES.items():
        for p in eval_ps:
            rows.append(make_example(p, "desktop_action", {"action": act}))
    for mins, lbl in [(4, "soup"), (12, "bread"), (20, "rice")]:
        rows.append(make_example(f"put on a {mins} minute countdown for {lbl}", "desktop_action", {"action": "set_timer", "minutes": mins, "label": lbl}))
    for mins in [6, 15, 40]:
        rows.append(make_example(f"count down {mins} minutes from now", "desktop_action", {"action": "set_timer", "minutes": mins}))

    for txt in DICTATE_PHRASES_EVAL:
        rows.append(make_example(f"please dictate into the active field {txt}", "dictate_text", {"text": txt}))

    for p in SEE_SCREEN_EVAL:
        rows.append(make_example(p, "see_screen", {"question": p}))

    for q, ans in QUICK_REPLIES_EVAL:
        rows.append(make_example(q, "quick_reply", {"text": ans}))

    for p in ESCALATE_LOCAL_EVAL:
        rows.append(make_example(p, "escalate", {"target": "local"}, category="escalate_local"))

    for p in ESCALATE_AGENT_EVAL:
        rows.append(make_example(p, "escalate", {"target": "agent"}, category="escalate_agent"))

    # Held-out multi-turn eval cases
    rows.append(make_example(
        "actually switch it to everforest instead",
        "set_theme", {"theme": "everforest"},
        history=[{"role": "user", "content": "use nord"}, {"role": "assistant", "content": "Switching theme to nord."}],
        category="multiturn",
    ))
    rows.append(make_example(
        "still too loud bring it down more",
        "adjust_audio", {"action": "down"},
        history=[{"role": "user", "content": "lower volume"}, {"role": "assistant", "content": "Turned volume down."}],
        category="multiturn",
    ))
    rows.append(make_example(
        "and how does that compare to full fine tuning",
        "escalate", {"target": "local"},
        history=[{"role": "user", "content": "explain LoRA"}, {"role": "assistant", "content": "LoRA adapts low-rank weights."}],
        category="multiturn",
    ))
    rows.append(make_example(
        "now push that branch to my fork",
        "escalate", {"target": "agent"},
        history=[{"role": "user", "content": "commit the changes"}, {"role": "assistant", "content": "Committed cleanly."}],
        category="multiturn",
    ))

    rng.shuffle(rows)
    return rows


def build_eval_hard() -> list[dict[str, Any]]:
    """Real-world multi-turn, anti-sticky, and unsupported-action stress suite.

    Strictly disjoint from train.jsonl (zero exact user-text overlap); targets
    real failure modes observed during live handheld voice dogfooding.
    """
    rows: list[dict[str, Any]] = []

    def add(
        user_text: str,
        tool_name: str,
        tool_args: dict[str, Any],
        *,
        history: list[dict[str, str]] | None = None,
        category: str,
    ) -> None:
        rows.append(make_example(user_text, tool_name, tool_args, history=history, category=category))

    h_firefox = [{"role": "user", "content": "Open Firefox."}, {"role": "assistant", "content": "Opening Firefox."}]
    h_steam = [{"role": "user", "content": "Open Steam."}, {"role": "assistant", "content": "Opening Steam."}]
    h_term = [{"role": "user", "content": "Open a terminal."}, {"role": "assistant", "content": "Opening terminal."}]
    h_url = [{"role": "user", "content": "Navigate to weather.com."}, {"role": "assistant", "content": "Opening weather.com."}]
    h_hn = [{"role": "user", "content": "Show me Hacker News."}, {"role": "assistant", "content": "Opening news.ycombinator.com."}]
    h_theme = [{"role": "user", "content": "Try rose pine."}, {"role": "assistant", "content": "Switching theme to Rose Pine."}]
    h_vol_dn = [{"role": "user", "content": "Turn the volume down."}, {"role": "assistant", "content": "Turned volume down."}]
    h_typed = [{"role": "user", "content": "Type hello."}, {"role": "assistant", "content": "Typed."}]
    h_retry = [{"role": "user", "content": "Close it."}, {"role": "assistant", "content": "Sorry, could you say that again?"}]
    h_closed = [{"role": "user", "content": "Close."}, {"role": "assistant", "content": "Closed the window."}]

    # 1. Active window close WITH prior app/retry history -> window_action(close)
    for text, hist in [
        ("Close this focused window.", h_firefox),
        ("Close it right now.", h_steam),
        ("Shut this active window.", h_term),
        ("Close the active window please.", h_retry),
        ("Shut it down right here.", h_firefox),
        ("Dismiss this window.", h_url),
        ("Close this.", h_steam),
        ("Close window.", h_retry),
    ]:
        add(text, "window_action", {"action": "close"}, history=hist, category="hard_close_active")

    # 2. Named-app close/quit/kill (foreground or background) -> escalate(agent)
    for text, hist in [
        ("Close Blender.", None),
        ("Quit Thunderbird.", None),
        ("Kill VLC.", h_firefox),
        ("Exit Audacity.", h_term),
        ("Shut down Slack.", h_steam),
        ("Close GIMP for me.", h_closed),
        ("Terminate LibreOffice.", None),
        ("Stop Kdenlive right now.", h_theme),
    ]:
        add(text, "escalate", {"target": "agent"}, history=hist, category="hard_close_named")

    # 3. Anti-sticky tool transitions (different tool or reversal after history)
    add("Give me a new wallpaper instead.", "set_theme", {"theme": "next_background"}, history=h_theme, category="hard_antisticky")
    add("Switch the wallpaper.", "set_theme", {"theme": "next_background"}, history=h_theme, category="hard_antisticky")
    add("Crank volume all the way to maximum.", "adjust_audio", {"action": "set", "value": 100}, history=h_vol_dn, category="hard_antisticky")
    add("Put speaker volume at full blast.", "adjust_audio", {"action": "set", "value": 100}, history=h_vol_dn, category="hard_antisticky")
    add("Put the sound at halfway.", "adjust_audio", {"action": "set", "value": 50}, history=h_vol_dn, category="hard_antisticky")
    add("Open Bluetooth settings.", "open_panel", {"panel": "bluetooth"}, history=h_firefox, category="hard_antisticky")
    add("Dim the display a bit.", "adjust_display", {"action": "down"}, history=h_theme, category="hard_antisticky")
    add("Jump to workspace four.", "switch_workspace", {"target": "4"}, history=h_url, category="hard_antisticky")
    add("How is my battery?", "desktop_action", {"action": "battery"}, history=h_steam, category="hard_antisticky")
    add("Switch over to grubbox please.", "set_theme", {"theme": "gruvbox"}, history=h_firefox, category="hard_antisticky")
    add("Put on matt black.", "set_theme", {"theme": "matte-black"}, history=h_theme, category="hard_antisticky")
    add("Try lumen theme.", "set_theme", {"theme": "lumon"}, history=h_theme, category="hard_antisticky")

    # 4. Anti-sticky ambient chatter / reactions / fragments after tool history -> escalate(local)
    for text, hist in [
        ("Pretty chilly outside today, forty eight degrees.", h_url),
        ("Yeah okay got it.", h_url),
        ("Whoa that color scheme looks slick.", h_theme),
        ("Nope, forget it.", h_theme),
        ("Wait a sec, I need to check on dinner.", h_closed),
        ("We are seeing dropped frames around seventy two percent.", h_retry),
        ("Hold on, let me grab a photo with my camera.", h_theme),
        ("Oh funny, I said the word type and it typed everything.", h_typed),
        ("Why did it dictate my whole comment like that?", h_typed),
        ("That song is awesome.", h_closed),
        ("Start.", None),
        ("Open up.", None),
        ("Three paragraphs.", None),
        ("Never mind, skip it.", h_firefox),
        ("No thanks.", h_theme),
    ]:
        add(text, "escalate", {"target": "local"}, history=hist, category="hard_ambient_meta")

    # 5. Terminal command execution (incl. "type X and execute/press enter") -> escalate(agent)
    for text, hist in [
        ("Execute the uptime command.", h_term),
        ("Type htop and execute it in the terminal.", h_term),
        ("Enter the command free -h and hit enter.", h_term),
        ("Run fastfetch inside that terminal window.", h_term),
        ("Type ls -la then press enter.", None),
        ("Execute ip addr in the open shell.", h_term),
    ]:
        add(text, "escalate", {"target": "agent"}, history=hist, category="hard_term_exec")

    # 6. UI navigation, scrolling, selecting, pasting, deleting typed text -> escalate(agent)
    for text, hist in [
        ("Scroll down the page.", h_hn),
        ("Scroll up a little.", h_hn),
        ("Move down to highlight the synthwave station.", h_firefox),
        ("Select the third link in the open window.", h_hn),
        ("Erase the text you just typed.", h_typed),
        ("Backspace what was just dictated.", h_typed),
        ("Paste that summary into the open editor.", h_term),
        ("Switch to the chillhop channel in the audio player.", h_closed),
    ]:
        add(text, "escalate", {"target": "agent"}, history=hist, category="hard_ui_nav")

    # 7. Compound multi-step commands -> escalate(agent)
    for text, hist in [
        ("Open a text editor and draft a haiku about Linux.", None),
        ("Launch a terminal and inspect the running containers.", None),
        ("Play synthwave music in cliamp on the retro channel.", h_closed),
        ("Open Chromium and log into my cloud dashboard.", None),
        ("Change to Nord and also open my project notes.", None),
    ]:
        add(text, "escalate", {"target": "agent"}, history=hist, category="hard_compound")

    # 8. Unsupported status queries & custom services/plugins -> escalate(agent)
    for text, hist in [
        ("What is my speaker volume set to right now?", h_vol_dn),
        ("Check the current audio volume percentage.", h_vol_dn),
        ("What brightness level is the screen at?", h_theme),
        ("Which desktop theme is currently active?", h_theme),
        ("Restart the Quickshell desktop bar.", None),
        ("Reload the Hyprland compositor.", None),
        ("Stop the local Ollama daemon.", None),
        ("Open the handheld hardware plugin overlay.", None),
        ("Launch the custom controller OSD settings.", None),
        ("Check whether the speech proxy service is active.", None),
    ]:
        add(text, "escalate", {"target": "agent"}, history=hist, category="hard_status_service")

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_rows = build_train(random.Random(args.seed))
    eval_rows = build_eval(random.Random(args.seed + 1))
    eval_hard_rows = build_eval_hard()

    # Guarantee zero exact user-text overlap between train and BOTH eval suites.
    eval_texts = {
        r["messages"][-1]["content"].strip().lower().rstrip(".?!")
        for r in (*eval_rows, *eval_hard_rows)
    }
    before = len(train_rows)
    train_rows = [
        r for r in train_rows
        if r["messages"][-1]["content"].strip().lower().rstrip(".?!") not in eval_texts
    ]
    dropped = before - len(train_rows)

    for name, data in (
        ("train.jsonl", train_rows),
        ("eval.jsonl", eval_rows),
        ("eval_hard.jsonl", eval_hard_rows),
    ):
        path = args.out_dir / name
        with path.open("w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=True) + "\n")

    n_mt = sum(1 for r in train_rows if len(r["messages"]) > 2)
    print(
        f"Wrote {len(train_rows)} train examples ({n_mt} multi-turn, {100*n_mt/len(train_rows):.1f}%; "
        f"dropped {dropped} overlaps), {len(eval_rows)} standard eval, and {len(eval_hard_rows)} hard stress eval examples."
    )
    print("Train distribution:", dict(Counter(r["tool_name"] for r in train_rows).most_common()))
    print("Eval-hard distribution:", dict(Counter(r["category"] for r in eval_hard_rows).most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
