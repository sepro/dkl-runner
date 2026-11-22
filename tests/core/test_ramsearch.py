from dkl_core.tools.ramsearch import Scan, changed_in_all, consistent_changes, diff


def test_scan_narrows_to_increasing_byte():
    scan = Scan(start=0xC000)
    scan.begin(bytes([5, 5, 5, 5]))
    assert scan.filter(bytes([6, 5, 4, 5]), "increased") == 1
    assert scan.candidates == {0xC000}


def test_scan_eq_filter():
    scan = Scan(start=0xC000)
    scan.begin(bytes([1, 2, 3]))
    scan.filter(bytes([1, 2, 3]), "eq 0x02")
    assert scan.candidates == {0xC001}


def test_diff_and_consistent_changes():
    before = bytes([0, 0, 0])
    first = diff(before, bytes([1, 7, 0]))
    second = diff(before, bytes([1, 9, 0]))
    assert consistent_changes([first, second]) == {0xC000: (0, 1)}
    assert changed_in_all([first, second]) == {0xC000, 0xC001}
