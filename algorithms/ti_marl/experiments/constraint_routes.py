"""Prepare local electrical routes within one packed snapshot."""

import struct


def prepare_routes(module, routes, numbers, matrix, reuse):
    # Only the constant incidence matrix may be shared. Preserve the row
    # order, shape and exact coefficients, including the sign of zero.
    # Bounds and all other features are always read from this site's slice.
    normalized = {}
    for route in routes:
        if route is None:
            yield None
            continue
        edges, fields = route
        section, rows = edges
        if reuse and section.stop - section.start <= 512:
            coefficients = numbers[section]
            if all(type(x) is float for x in coefficients):
                key = rows, struct.pack(f"={len(coefficients)}d", *coefficients)
                if key not in normalized:
                    normalized[key] = module._routing(matrix(edges))
                yield (matrix(fields), *normalized[key])
                continue
        yield (matrix(fields), *module._routing(matrix(edges)))
