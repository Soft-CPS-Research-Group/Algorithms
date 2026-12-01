"""Source-checkout compatibility entry point for the packaged checkpoint selector."""

from algorithms.runtime.chapter7_selection import BLOCK_TRANSITIONS, BLOCKS, main, rank_checkpoints

__all__ = ["BLOCKS", "BLOCK_TRANSITIONS", "main", "rank_checkpoints"]


if __name__ == "__main__":
    main()
