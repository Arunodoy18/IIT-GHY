"""One module per paper. Each has

    NAME             label used in tables
    samples(pieces, part, quick)   -> dict of arrays, built only from that user's pieces of that part
    run(data, users, device, seed, quick, log) -> ({user: score for every test sample}, real user of each test sample)
                     scores: higher = more genuine; users are given as indices into `users`
"""
from . import ciaramella, durmaz, szilagyi, tao

METHODS = {"tao": tao, "ciaramella": ciaramella, "szilagyi": szilagyi, "durmaz": durmaz}
