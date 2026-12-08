from pathlib import Path
import re

from mkdocs.structure.files import File


def on_files(files, config):
    root = Path(config.config_file_path).resolve().parent
    index = (Path(config.docs_dir) / "index.md").read_text(encoding="utf-8")
    for src in sorted(set(re.findall(r'<img src="(examples/output/[\w.-]+\.png)(?:\?[^"]*)?"', index))):
        if not (root / src).is_file():
            raise FileNotFoundError(src)
        files.append(File(src, str(root), config.site_dir, config.use_directory_urls))
    return files
