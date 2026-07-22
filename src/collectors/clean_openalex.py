"""Clean OpenAlex raw papers. Keeps only HDC-relevant ones."""
from src.collectors._clean_common import clean_source


def main():
    clean_source("openalex")


if __name__ == "__main__":
    main()