# cython: language_level=3

def rit_impl(str file_content):
    cdef list lines
    cdef Py_ssize_t n, i, start_index
    cdef str line, first, s
    cdef list _all
    cdef list parts
    cdef object obj

    if "__all__" not in file_content:
        return []

    lines = file_content.splitlines()
    n = len(lines)
    start_index = -1
    i = n - 1
    while i >= 0:
        line = <str>lines[i]
        if len(line) >= 7 and line[0] == u'_' and line.startswith("__all__"):
            start_index = i
            break
        i -= 1

    if start_index < 0:
        return []

    first = <str>lines[start_index]

    if first.endswith("]"):
        parts = first.split("=")[1].strip(" []").split(",")
        return [(<str>obj).strip("\"' ") for obj in parts]

    _all = []
    i = start_index + 1
    while i < n:
        s = <str>lines[i]
        if s.strip() == "]":
            return _all
        _all.append(s.strip("\"', "))
        i += 1
    return _all
