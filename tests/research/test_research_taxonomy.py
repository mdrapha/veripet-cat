from pathlib import Path

from veripet.research.taxonomy import BreedTaxonomy


def test_taxonomy_resolves_aliases():
    taxonomy = BreedTaxonomy.from_csv(
        Path("references/cat_breed_taxonomy/cat_breed_aliases.csv")
    )
    assert taxonomy.normalize("Maine coon") == "Maine Coon"
    assert taxonomy.normalize("british_short_hair") == "British Shorthair"
    assert taxonomy.normalize(None) == "breed_unknown"
