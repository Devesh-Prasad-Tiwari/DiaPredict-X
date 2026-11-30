"""
DiaPredict-X: Sidebar Links and Route Audit Script
"""
import glob
import re
from html.parser import HTMLParser

class SidebarLinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_sidebar = False
        self.current_tag = None
        self.current_href = None
        self.current_text = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if tag == "aside" and "app-sidebar" in attrs_dict.get("class", ""):
            self.in_sidebar = True
        elif self.in_sidebar and tag == "a":
            self.current_href = attrs_dict.get("href")
            self.current_text = []

    def handle_endtag(self, tag):
        if tag == "aside" and self.in_sidebar:
            self.in_sidebar = False
        elif self.in_sidebar and tag == "a":
            text = " ".join("".join(self.current_text).split())
            if self.current_href:
                self.links.append((self.current_href, text))
            self.current_href = None
            self.current_text = []

    def handle_data(self, data):
        if self.in_sidebar and self.current_href is not None:
            self.current_text.append(data)


def main():
    files = sorted(glob.glob("frontend/**/*.html", recursive=True))
    for f in files:
        parser = SidebarLinkParser()
        with open(f, "r", encoding="utf-8") as fh:
            parser.feed(fh.read())
        print(f"=== {f} ({len(parser.links)} links) ===")
        for href, text in parser.links:
            print(f"  [{text}] -> {href}")

if __name__ == "__main__":
    main()

