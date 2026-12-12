"""The off-wire fixture header must name the pinned release and cite each recapture."""
from _off_wire_pin import check_header, fixture_dir, release_pin


def test_off_wire_fixture_header_matches_the_release_pin_and_cites_recaptures():
    assert fixture_dir().is_dir()
    assert check_header() == release_pin()
