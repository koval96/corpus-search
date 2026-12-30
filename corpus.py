"""Корпус: AsciiDoc-исходники Pro Git -> дерево разделов."""
import re
from dataclasses import dataclass, field
from pathlib import Path

CORPUS_DIR = Path(__file__).parent / "corpus"


@dataclass
class Section:
    id: str
    title: str
    parent: str | None
    text: str = ""
    children: list = field(default_factory=list)
    refs: list = field(default_factory=list)


def read_with_includes(path, root):
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"include::(.+?)\[", line)
        if m:
            target = root / m[1] if (root / m[1]).exists() else path.parent / m[1]
            lines += read_with_includes(target, root)
        else:
            lines.append(line)
    return lines


def clean(line):
    if re.match(r"(\[.*\]|image::.*|//.*|-{4,}|\.{4,}|={4,}|\*{4,}|\|={3,}|--|\+)\s*$", line):
        return ""
    line = re.sub(r"\(\(\(.*?\)\)\)", "", line)
    line = re.sub(r"<<[^<>,]+,([^<>]+)>>", r"\1", line)
    return line.rstrip()


def load_sections(corpus_dir=CORPUS_DIR):
    sections, anchors, raw_refs = {}, {}, {}
    for chapter in sorted(corpus_dir.glob("ch*.asc")):
        counters = [int(chapter.name[2:4])]
        current, pending, in_code = None, [], None
        for line in read_with_includes(chapter, corpus_dir):
            if re.fullmatch(r"-{4,}|\.{4,}", line.strip()):
                in_code = None if in_code == line.strip() else (in_code or line.strip())
                continue
            heading = None if in_code else re.match(r"(={2,6}) (.+)", line)
            anchor = None if in_code else re.fullmatch(r"\[\[([^\]]+)\]\]", line.strip())
            if anchor:
                pending.append(anchor[1])
            elif heading:
                depth = len(heading[1]) - 2
                if depth:
                    counters = counters[:depth + 1] + [0] * (depth + 1 - len(counters))
                    counters[depth] += 1
                sid = ".".join(map(str, counters))
                parent = sid.rpartition(".")[0] or None
                title = clean(heading[2])
                current = sections[sid] = Section(sid, title, parent, title + "\n")
                raw_refs[sid] = []
                if parent:
                    sections[parent].children.append(sid)
                anchors.update({a: sid for a in pending})
                pending = []
            elif current:
                if line.strip() and pending:
                    anchors.update({a: current.id for a in pending})
                    pending = []
                if in_code:
                    current.text += line.rstrip() + "\n"
                else:
                    raw_refs[current.id] += re.findall(r"<<([^<>,]+)", line)
                    current.text += clean(line) + "\n"

    def title_of(ref, source):
        target = anchors.get(ref.split("#")[-1])
        return f"«{sections[target].title}»" if target and target != source else ""

    for sid, section in sections.items():
        text = re.sub(r"<<([\w#.-]+)>>", lambda m: title_of(m[1], sid), section.text)
        section.text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n\n"
        targets = [anchors.get(r.split("#")[-1]) for r in raw_refs[sid]]
        section.refs = sorted({t for t in targets if t and t != sid})
    return sections


if __name__ == "__main__":
    secs = load_sections()
    for s in secs.values():
        refs = f"  -> {', '.join(s.refs)}" if s.refs else ""
        print(f"{'  ' * s.id.count('.')}{s.id} {s.title} [{len(s.text)}]{refs}")
    chars = sum(len(s.text) for s in secs.values())
    print(f"\nРазделов: {len(secs)}, символов: {chars}, страниц по 1800 знаков: {chars / 1800:.0f}")
