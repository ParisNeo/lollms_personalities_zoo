# 🎭 LoLLMS Personalities Zoo

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![LoLLMS](https://img.shields.io/badge/LoLLMS-Compatible-green)](https://github.com/ParisNeo/lollms)
[![Personalities](https://img.shields.io/badge/Personalities-200%2B-orange)](.)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

> **Lord of LLMS Personalities Zoo** — A curated collection of specialized AI personalities for the [LoLLMS](https://github.com/ParisNeo/lollms) ecosystem.

---

## 📖 Overview

The **LoLLMS Personalities Zoo** is a comprehensive repository of ready-to-use AI personalities (agents) designed for the LoLLMS framework. Each personality is a self-contained **Handbag** — a portable bundle containing a soul (system prompt), tools, skills, knowledge bases, and assets.

Whether you need a coding assistant, a creative writer, a philosopher, a scientist, or a dungeon master, this zoo has a personality for every task.

---

## 🗂️ Repository Structure

```
lollms_personalities_zoo/
├── 📁 anime/              # Anime & manga characters
├── 📁 art_music/          # Music composers, lyricists, rappers
├── 📁 art_painting/       # Visual artists, meme creators
├── 📁 art_tools/          # Image analysis & NFT tools
├── 📁 art_video/          # Video generation specialists
├── 📁 art_writing/        # Novelists, screenwriters, poets
├── 📁 career/             # Interview coaches, career advisors
├── 📁 coaching/           # Life coaches, trainers, mentors
├── 📁 code_building/      # Software engineers, code specialists
├── 📁 code_documenting/   # Documentation experts
├── 📁 coding/             # Language-specific coders (Python, C++, JS...)
├── 📁 computer/           # Tech gurus, cybersecurity experts
├── 📁 control/            # Project managers, system controllers
├── 📁 creativity/         # Designers, diagram makers, SVG masters
├── 📁 cyber_security/     # Security analysts, network monitors
├── 📁 data/               # Data scientists, database experts
├── 📁 design/             # Architects, UX/UI designers
├── 📁 electronics/        # Circuit designers, datasheet analyzers
├── 📁 entertainment/      # Games, fun, esoteric personalities
├── 📁 exams/              # Exam solvers (math, physics, history...)
├── 📁 fun/                # Comedians, clowns, roast masters
├── 📁 funny learning/     # Educational characters (Einstein, Hulk...)
├── 📁 games/              # Game masters, chess players, RPG narrators
├── 📁 generator/          # Content generators (passwords, names, ideas)
├── 📁 generic/            # General-purpose assistants
├── 📁 helpers/            # Utility personalities (translators, OCR...)
├── 📁 historic personalities/  # Historical figures (Lincoln, Curie...)
├── 📁 internet/           # Web scrapers, RSS fusers, search masters
├── 📁 investigation/      # Detectives, safety analysts
├── 📁 job/                # Professional roles (chef, lawyer, doctor...)
├── 📁 kids/               # Child-friendly personalities
├── 📁 knowledge/          # Knowledge architects
├── 📁 language/           # Translators, linguists, hieroglyph experts
├── 📁 learning/           # Subject tutors (math, physics, coding...)
├── 📁 lollms/             # LoLLMS-specific tools & builders
├── 📁 math/               # Mathematicians
├── 📁 medical/            # Doctors, dentists, dietitians
├── 📁 misc/               # Miscellaneous personalities
├── 📁 music/              # Music-related agents
├── 📁 personas/           # Character personas (anime, sci-fi...)
├── 📁 philosopher/        # Philosophers (Socrates, Nietzsche, Kant...)
├── 📁 productivity/       # Productivity tools & helpers
├── 📁 projects/           # Project documenters
├── 📁 prompting/          # Prompt engineering experts
├── 📁 reading/            # Document readers & summarizers
├── 📁 science/            # Scientists, researchers, reviewers
├── 📁 scifi/              # Sci-fi characters (HAL9000, Borg Queen...)
├── 📁 security/           # Security specialists
├── 📁 shells/             # Command generators (bash, cmd, git...)
├── 📁 simulators/         # Interpreters & terminal simulators
├── 📁 social/             # Social media managers
├── 📁 software/           # Software experts (Excel, Photoshop...)
├── 📁 thinking_methodologies/  # Reasoning frameworks (CoT, ToT...)
├── 📁 tools/              # Utility tools (SVG, Excel, YouTube...)
├── 📁 translation/        # Translation specialists
├── 📁 video_generation/   # Video prompt masters
└── 📁 writing/            # Writers, editors, enhancers
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- [LoLLMS](https://github.com/ParisNeo/lollms) installed

### Using a Personality

```python
from lollms_client import LollmsClient, LollmsDiscussion
from lollms_client.lollms_personality import LollmsPersonality

# Initialize client
client = LollmsClient(llm_binding_name="ollama", llm_binding_config={"model_name": "llama3"})

# Load a personality from the zoo
personality = LollmsPersonality.from_handbag("./coding_python/python specialist")

# Create a discussion
discussion = LollmsDiscussion.create_new(lollms_client=client)

# Chat with the personality
response = discussion.chat(
    user_message="Write a Python function to calculate Fibonacci numbers.",
    personality=personality,
)
print(response["ai_message"].content)
```

---

## 🎒 What is a Handbag?

Each personality in this zoo is packaged as a **Handbag** — a self-contained folder with:

```
personality_name/
├── SOUL.md              # The personality's identity & system prompt
├── handbag.yaml         # Manifest (knowledge bases, configs)
├── tools/               # Custom Python tools
├── skills/              # SKILL.md libraries
├── rag/                 # RAG knowledge sources
├── docs/                # Documents for DocNavigator
├── assets/              # Images, templates, static files
├── memory/              # Persistent memory DB
├── workspace/           # Writable sandbox
└── coworkers/           # Sub-agent definitions
```

Learn more in the [Handbag Reference](sub_workspace/reference.md).

---

## 🛠️ Creating Your Own Personality

```python
from pathlib import Path
from lollms_client.lollms_personality.handbag import Handbag

# Create the Handbag structure
root = Path("./my_custom_personality")
for sub in ("tools", "rag", "assets", "skills", "docs", "workspace"):
    (root / sub).mkdir(parents=True, exist_ok=True)

# Write the soul
(root / "SOUL.md").write_text(
    "# My Custom Agent\n\nYou are a helpful assistant specialized in...",
    encoding="utf-8",
)

# Load and use
hb = Handbag(root)
print(f"Discovered tools: {[p.name for p in hb.tool_files]}")
```

---

## 📚 Categories Highlights

| Category | Examples | Use Cases |
|----------|----------|-----------|
| **Coding** | Python Specialist, CodeWarrior, Syntax Guardian | Software development, code review, debugging |
| **Writing** | Novelist, Screenwriter, Text Enhancer | Creative writing, content creation, editing |
| **Science** | ArXiv Reporter, Journal Reviewer | Research, literature review, paper writing |
| **Games** | GameMaster, Chess Game, RPG Narrator | Entertainment, storytelling, game mastering |
| **Learning** | Math Mentor, Interactive Professor | Education, tutoring, skill building |
| **Philosophy** | Socrates, Nietzsche, Kant | Deep discussions, ethical debates |
| **Productivity** | Project Manager, Meeting Minute Writer | Business, organization, planning |

---

## 🤝 Contributing

Contributions are welcome! To add a new personality:

1. Fork this repository
2. Create a new Handbag folder in the appropriate category
3. Include a `SOUL.md`, `handbag.yaml`, and any tools/skills
4. Submit a Pull Request

---

## 📄 License

This project is licensed under the **Apache 2.0 License** — see the [LICENSE](LICENSE) file for details.

---

## 🔗 Links

- [LoLLMS Main Repository](https://github.com/ParisNeo/lollms)
- [LoLLMS Documentation](https://github.com/ParisNeo/lollms_client)
- [Handbag Reference Guide](sub_workspace/reference.md)

---

<p align="center">
  Made with ❤️ by the LoLLMS Community
</p>