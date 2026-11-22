from dkl_core.memory import MemoryMap

REQUIRED_IDS = {"V01", "V02", "V03", "V04", "V05", "V06", "V07", "V08", "V09"}


def test_memory_map_loads():
    memory_map = MemoryMap.load()
    assert memory_map.variables


def test_ids_are_unique():
    ids = [var.id for var in MemoryMap.load().variables.values()]
    assert len(ids) == len(set(ids))


def test_all_required_variables_are_listed():
    memory_map = MemoryMap.load()
    required = {var.id for var in memory_map.variables.values() if var.required}
    assert required == REQUIRED_IDS


def test_unknown_means_no_address_and_the_reverse():
    for name, var in MemoryMap.load().variables.items():
        assert (var.status == "unknown") == (var.address is None), name


def test_verified_variables_name_their_test():
    for name, var in MemoryMap.load().variables.items():
        if var.status == "verified":
            assert var.verified_by, name


def test_read_little_and_big_endian():
    memory_map = MemoryMap.load()
    address = memory_map.variables["player_x"].address
    assert address is not None
    fake_memory = {address: 0x01, address + 1: 0x02, address + 2: 0x03}
    assert memory_map.read(fake_memory, "player_x", byte_order="little") == 0x030201
    assert memory_map.read(fake_memory, "player_x", byte_order="big") == 0x010203


def test_player_fields_sit_in_the_player_structure():
    # Phase 1 found the player at 0xC600, outside the object table: state +0, x +3, y +6.
    memory_map = MemoryMap.load()
    base = memory_map.player["base"]
    assert memory_map.variables["player_state"].address == base
    assert memory_map.variables["player_x"].address == base + 3
    assert memory_map.variables["player_y"].address == base + 6
