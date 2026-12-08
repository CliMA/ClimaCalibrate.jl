# Printing helpers shared by the submodules, which import them from here

import Dates

"""
    print_aligned(io, rows)

Print each `label => value` pair in `rows` to `io` as `label: value`, padding
the labels so that the values line up.
"""
function print_aligned(io, rows)
    isempty(rows) && return nothing
    width = maximum(row -> textwidth(first(row)), rows) + 1
    for (label, value) in rows
        println(io, rpad(label * ":", width), " ", value)
    end
    return nothing
end

"""
    _format_duration(seconds)

Return `seconds`, rounded to whole seconds, as a human readable string like
`"1 hour, 2 minutes, 5 seconds"`.

Return `"0 seconds"` if `seconds` rounds to zero.
"""
function _format_duration(seconds)
    seconds = round(Int, seconds)
    # `Dates.canonicalize` turns zero seconds into an "empty period"
    iszero(seconds) && return "0 seconds"
    return string(Dates.canonicalize(Dates.Second(seconds)))
end

"""
    _print_block(io, title, text)

Print `title:` on its own line to `io`, followed by `text` with each line
indented by two spaces.
"""
function _print_block(io, title, text)
    println(io, title, ":")
    print(io, replace(rstrip(text), r"^(?=.)"m => "  "))
end
