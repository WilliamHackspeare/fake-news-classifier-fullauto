"""Tests for scraper modules."""

import pytest

from src.data.database import Rating
from src.scrapers.snopes import SnopesScraper, RATING_MAP as SNOPES_MAP
from src.scrapers.politifact import PolitifactScraper, RATING_MAP as PF_MAP
from src.scrapers.fullfact import FullFactScraper, RATING_MAP as FF_MAP


class TestSnopesRatingNormalization:
    def setup_method(self):
        self.scraper = SnopesScraper(delay=0)

    def test_true_rating(self):
        assert self.scraper.normalize_rating("true") == Rating.TRUE

    def test_false_rating(self):
        assert self.scraper.normalize_rating("false") == Rating.FALSE

    def test_mixture_rating(self):
        assert self.scraper.normalize_rating("mixture") == Rating.MIXED

    def test_mostly_true(self):
        assert self.scraper.normalize_rating("mostly true") == Rating.MOSTLY_TRUE

    def test_unknown_returns_none(self):
        assert self.scraper.normalize_rating("something unknown") is None

    def test_all_mappings_valid(self):
        for key, value in SNOPES_MAP.items():
            assert isinstance(value, Rating)


class TestPolitifactRatingNormalization:
    def setup_method(self):
        self.scraper = PolitifactScraper(delay=0)

    def test_true(self):
        assert self.scraper.normalize_rating("true") == Rating.TRUE

    def test_pants_on_fire(self):
        assert self.scraper.normalize_rating("pants on fire") == Rating.FALSE

    def test_half_true(self):
        assert self.scraper.normalize_rating("half true") == Rating.MIXED

    def test_mostly_true_with_hyphen(self):
        assert self.scraper.normalize_rating("mostly-true") == Rating.MOSTLY_TRUE

    def test_unknown(self):
        assert self.scraper.normalize_rating("unknown rating") is None


class TestFullFactRatingNormalization:
    def setup_method(self):
        self.scraper = FullFactScraper(delay=0)

    def test_correct(self):
        assert self.scraper.normalize_rating("correct") == Rating.TRUE

    def test_incorrect(self):
        assert self.scraper.normalize_rating("incorrect") == Rating.FALSE

    def test_misleading(self):
        assert self.scraper.normalize_rating("misleading") == Rating.MOSTLY_FALSE

    def test_needs_context(self):
        assert self.scraper.normalize_rating("needs context") == Rating.MIXED

    def test_substring_match(self):
        assert self.scraper.normalize_rating("this claim is misleading and needs correction") == Rating.MOSTLY_FALSE
