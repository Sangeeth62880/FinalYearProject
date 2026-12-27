import pytest

from assistant.paths import ensure_inside_roots, is_hidden


@pytest.fixture
def root(tmp_path):
    root = tmp_path.resolve() / "a"
    root.mkdir()
    return root


def make_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def test_file_inside(root):
    file = make_file(root / "docs" / "notes.txt")
    assert ensure_inside_roots(file, [root]) == file


def test_root_itself(root):
    assert ensure_inside_roots(root, [root]) == root


def test_second_root(root, tmp_path):
    file = make_file(tmp_path.resolve() / "other" / "notes.txt")
    assert ensure_inside_roots(file, [root, file.parent]) == file


def test_dotdot_that_stays_inside(root):
    file = make_file(root / "notes.txt")
    (root / "docs").mkdir()
    assert ensure_inside_roots(root / "docs" / ".." / "notes.txt", [root]) == file


def test_dotdot_escape(root):
    make_file(root.parent / "secret.txt")
    with pytest.raises(PermissionError):
        ensure_inside_roots(root / ".." / "secret.txt", [root])


def test_symlink_to_outside(root):
    link = root / "link.txt"
    link.symlink_to(make_file(root.parent / "secret.txt"))
    with pytest.raises(PermissionError):
        ensure_inside_roots(link, [root])


def test_symlink_to_inside(root):
    file = make_file(root / "notes.txt")
    link = root / "link.txt"
    link.symlink_to(file)
    assert ensure_inside_roots(link, [root]) == file


def test_sibling_with_shared_prefix(root):
    """Root .../a must not allow .../ab, which a string prefix check would."""
    file = make_file(root.parent / "ab" / "notes.txt")
    assert str(file).startswith(str(root))
    for path in (file, file.parent):
        with pytest.raises(PermissionError):
            ensure_inside_roots(path, [root])


def test_no_roots_blocks_everything(root):
    with pytest.raises(PermissionError):
        ensure_inside_roots(root, [])


def test_unresolvable_path_is_blocked(root):
    with pytest.raises(PermissionError):
        ensure_inside_roots(root / "bad\0name", [root])


def test_visible_file_is_not_hidden(root):
    assert not is_hidden(make_file(root / "docs" / "notes.txt"), [root])


def test_root_itself_is_not_hidden(root):
    assert not is_hidden(root, [root])


def test_hidden_file(root):
    assert is_hidden(make_file(root / ".env"), [root])


def test_hidden_parent_folder(root):
    assert is_hidden(make_file(root / ".git" / "docs" / "config"), [root])


def test_hidden_component_above_the_root_is_ignored(tmp_path):
    root = tmp_path.resolve() / ".data" / "files"
    assert not is_hidden(make_file(root / "notes.txt"), [root])


def test_deepest_root_applies(root):
    file = make_file(root / ".config" / "notes.txt")
    assert not is_hidden(file, [root, root / ".config"])


def test_visible_link_to_hidden_file_and_hidden_link_to_visible_file(root):
    (root / "link").symlink_to(make_file(root / ".env"))
    (root / ".link").symlink_to(make_file(root / "notes.txt"))
    assert is_hidden(root / "link", [root])
    assert is_hidden(root / ".link", [root])


def test_is_hidden_outside_roots_raises(root):
    with pytest.raises(PermissionError):
        is_hidden(root.parent / "secret.txt", [root])
