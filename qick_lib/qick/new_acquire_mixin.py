"""Streaming acquisition mixin.

This module defines :class:`StreamingAcquireMixin`, which extends
:class:`~qick.qick_asm.AcquireMixin` (defined in ``qick_asm.py``) with
:meth:`StreamingAcquireMixin.stream_acquire`, a generator that yields
accumulated readout data as it is polled from the hardware.

Key differences vs :meth:`AcquireMixin.acquire`:

1. Data is yielded incrementally (once per packet of new shots received from the
   streamer) without waiting for the entire round or software averaging to complete.
2. The streamed data is minimally processed: no averaging over reps or rounds,
   and no thresholding. Each shot is returned individually. Length normalization
   and offset removal are optional (both on by default, so the units match
   the output of ``acquire()``).
3. Each ``'data'`` event packages the newly received shots into arrays of IQ data
   with dimensions ``(new_points, reads_per_shot[ch], 2)`` for each readout
   channel. Pre-shaped full-round raw buffers (filled with NaNs) are allocated at
   the start; newly arrived data replaces NaNs in place.

Typical usage::

    prog = YourProgramSubclass(soccfg, ...)  # AcquireProgramV2 subclass, setup_acquire() called
    for update in prog.stream_acquire(soc, rounds=R):
        if update['event'] == 'data':
            # per-poll incremental data
            partial = update['partial']        # dict: ro_ch -> ndarray(new_points, nreads, 2)
            start, stop = update['rep_slice']  # flattened shot indices within this round
            # optional full buffers so far (include_full=True):
            full = update.get('buffers')
        elif update['event'] == 'round-complete':
            round_raw = update['round_raw']    # list of full raw buffers for this round
        elif update['event'] == 'complete':    # only if return_end_of_exp_raw=True
            all_rounds = update['rounds_raw']  # list of rounds' raw buffers

Notes on shapes:
    * ``loop_dims``: list of ints; the flattened shot index progresses through the
      cartesian product of these dimensions in row-major order
      (use ``np.unravel_index(i, loop_dims)`` to recover loop indices).
    * For each readout channel i with ``reads_per_shot[i]`` triggers per shot, the
      raw buffer shape matches ``AcquireMixin.acc_buf``: ``(*loop_dims, reads_per_shot[i], 2)``,
      but is float (NaN = not yet received) instead of int64.
      We view it as ``(total_shots * reads_per_shot[i], 2)`` internally for assignment.
    * Incremental payloads reshape the newly received flat slice to
      ``(new_points, reads_per_shot[i], 2)`` before yielding.

Performance & memory:
    Preallocating NaN buffers avoids repeated concatenations and keeps memory
    constant per round. If copying large buffers every poll is undesired, keep
    ``include_full=False`` (the default) so they aren't attached to each incremental yield.
    ``return_end_of_exp_raw=True`` keeps a copy of every round, so memory grows with ``rounds``.

Limitations:
    * This is designed for the 'accumulated' acquisition path; decimated and
      ``run_rounds`` modes are not streamed here.
    * Requires firmware interface methods on ``soc`` matching those used by
      ``AcquireMixin`` (``start_readout``, ``poll_data``, etc.).
    * Breaking out of the generator early stops the tProc; the streamer itself is
      cleaned up by the next ``soc.start_readout()``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Generator, List

import numpy as np
from tqdm.auto import tqdm

from qick import obtain  # for remote (Pyro) compatibility, mirrors AcquireMixin
from .qick_asm import AcquireMixin  # reuse existing logic & helpers

logger = logging.getLogger(__name__)


class StreamingAcquireMixin(AcquireMixin):
    """Adds :meth:`stream_acquire`, a generator interface for streaming accumulated readout data.

    Yielded events (dicts):

    ``{'event': 'data', 'round', 'rep_slice', 'partial', 'stats'[, 'buffers']}``
        New shots. ``partial`` maps readout channel -> ndarray(new_points, nreads, 2);
        ``rep_slice`` is ``(start, stop)`` in flattened shot index within the round;
        ``stats`` is the streamer's stats for this packet;
        ``buffers`` (only if ``include_full=True``) maps readout channel -> copy of the raw buffer.

    ``{'event': 'round-complete', 'round', 'round_raw'}``
        End of a round. ``round_raw`` is a list (one per readout channel) of raw buffer copies.

    ``{'event': 'complete', 'rounds_raw'}``
        Only if ``return_end_of_exp_raw=True``: list of every round's ``round_raw``.
    """

    def stream_acquire(
        self,
        soc,
        rounds: int = 1,
        load_envelopes: bool = True,
        start_src: str = "internal",
        progress: bool = True,
        remove_offset: bool = True,
        len_normalize: bool = True,
        include_full: bool = False,
        return_end_of_exp_raw: bool = False,
    ) -> Generator[Dict[str, Any], None, None]:
        """Stream accumulated readout data, shot by shot, as it arrives.

        Parameters
        ----------
        soc : QickSoc
            Qick object
        rounds : int
            Number of times to rerun the program. Rounds are not averaged; each is streamed separately.
        load_envelopes : bool
            If True, load pulse envelopes.
        start_src : str
            "internal" (tProc starts immediately) or "external" (each round waits for an external trigger).
        progress : bool
            If True, display progress bars (rounds and shots).
        remove_offset : bool
            Subtract the readout's IQ offset (see ``AcquireMixin._ro_offset``).
            Only applied when ``len_normalize`` is True, same as ``acquire()``.
        len_normalize : bool
            Divide by the readout window length, giving the same units as ``acquire()``.
            Readouts with edge counting enabled are never normalized.
        include_full : bool
            If True, attach copies of the full raw buffers (NaN for shots not yet received)
            to each ``'data'`` event. This copies the whole buffer on every packet.
        return_end_of_exp_raw : bool
            If True, keep a copy of every round's raw buffers and yield them in a final ``'complete'`` event.
            Also stored in ``self.rounds_buf``. Memory grows linearly with ``rounds``.

        Yields
        ------
        dict
            Event dicts, see :class:`StreamingAcquireMixin`.
        """
        # Validate required acquisition parameters were set via setup_acquire().
        if any(x is None for x in [self.counter_addr, self.loop_dims, self.avg_level]):
            raise RuntimeError("data dimensions need to be defined with setup_acquire() before calling stream_acquire()")
        if rounds < 1:
            raise ValueError("rounds must be >= 1, got %r" % (rounds,))

        # Configure acquisition params similar to AcquireMixin.acquire() but mark a distinct type.
        self.acquire_params = {
            'type': 'accumulated_stream',
            'soc': soc,
            'start_src': start_src,
            'rounds_remaining': rounds,
            'remove_offset': remove_offset,
        }

        total_count = int(np.prod(self.loop_dims))  # total flattened shots per round
        ch_list = list(self.ro_chs)
        reads_per_shot = [ro['trigs'] for ro in self.ro_chs.values()]

        # Per-channel scaling, computed once up front instead of on every packet.
        # Mirrors AcquireMixin._average_buf(): edge-counting readouts are never length-normalized,
        # and the offset is only removed from length-normalized data.
        norm_lengths = []
        offsets = []
        for ch, ro in self.ro_chs.items():
            if len_normalize and not ro['edge_counting']:
                norm_lengths.append(ro['length'])
                # _ro_offset returns the DC offset on each decimated I/Q sample,
                # i.e. in length-normalized units
                offsets.append(self._ro_offset(ch, ro.get('ro_config')) if remove_offset else 0)
            else:
                norm_lengths.append(None)
                offsets.append(0)

        # Preallocate NaN-filled full buffers per channel (same shape as acc_buf in AcquireMixin).
        # These hold the raw data for the current round only; NaN = not yet received.
        # TODO: consider keeping buffers for all rounds instead of just one?
        self.acc_buf = [np.full((*self.loop_dims, nreads, 2), np.nan, dtype=float) for nreads in reads_per_shot]
        self.rounds_buf = []
        self.stats = []
        # Copies of every round's raw buffers, only filled if return_end_of_exp_raw=True
        all_rounds_raw: List[List[np.ndarray]] = []

        # Load program & configure (do not load data memory yet; mirror acquire())
        self.config_all(soc, load_envelopes=load_envelopes, load_mem=False)

        # Outer progress bar tracks rounds; an inner bar per round tracks shots.
        with tqdm(total=rounds, disable=not progress, desc="Rounds") as round_bar:
            for round_index in range(rounds):
                # Reset buffers to NaN for every round after the first
                # (the previous round's data was already copied out in its round-complete event).
                if round_index > 0:
                    for buf in self.acc_buf:
                        buf.fill(np.nan)

                # Prepare firmware for this round: same steps as AcquireMixin.prepare_round()
                # for the accumulated type. Configure capture (accumulated only, no decimated buffer),
                # reload data memory, zero the tProc shot counter, run any soc-specific pre-round setup
                # (e.g. RFboard checks ADC interrupts), and arm internal/external start.
                self.config_bufs(soc, enable_avg=True, enable_buf=False)
                soc.reload_mem()
                soc.clear_tproc_counter(addr=self.counter_addr)
                soc.prepare_round()
                soc.start_src(start_src)

                # Set once the round has fully completed; if we leave the try block without it
                # (consumer broke out of the loop / closed the generator, or an error was raised),
                # the finally block stops the tProc.
                finished = False
                try:
                    with tqdm(total=total_count, disable=not progress, desc="Shots",
                              leave=(rounds == 1)) as shot_bar:
                        # Start combined readout capture (similar to AcquireMixin.finish_round accumulated section).
                        # The streamer thread on the soc starts the tProc and pushes packets of new shots to a queue.
                        soc.start_readout(total_count, counter_addr=self.counter_addr,
                                          ch_list=ch_list, reads_per_shot=reads_per_shot)
                        count = 0  # number of shots (flattened) fully received this round
                        # Poll until all shots acquired
                        while count < total_count:
                            # poll_data() returns a list of (new_points, (d, stats)) packets, oldest first;
                            # d is a list (one per readout channel) of raw arrays of shape (new_points*nreads, 2).
                            # It may return an empty list if nothing arrived yet.
                            for new_points, (d, stats) in obtain(soc.poll_data()):
                                if new_points <= 0:
                                    continue
                                if count + new_points > total_count:
                                    raise RuntimeError("got too much data: count=%d, new_points=%d, total_count=%d"
                                                       % (count, new_points, total_count))
                                # Package incremental partial arrays per channel
                                # (also writes the raw data into self.acc_buf)
                                partial = {}
                                for ii, ch in enumerate(ch_list):
                                    partial[ch] = self._stream_store(ii, ch, d[ii], count, new_points,
                                                                     reads_per_shot[ii], norm_lengths[ii], offsets[ii])
                                rep_slice = (count, count + new_points)
                                count += new_points
                                self.stats.append(stats)
                                shot_bar.update(new_points)

                                event = {
                                    'event': 'data',
                                    'round': round_index,
                                    'rep_slice': rep_slice,
                                    'partial': partial,
                                    'stats': stats,
                                }
                                if include_full:
                                    # Provide current state of full buffers (copy to avoid external mutation)
                                    event['buffers'] = {ch: buf.copy() for ch, buf in zip(ch_list, self.acc_buf)}
                                yield event
                    finished = True
                finally:
                    if not finished:
                        # Consumer stopped iterating or an error occurred mid-round: don't leave the tProc running.
                        # The streamer is reset by the next soc.start_readout().
                        try:
                            soc.stop_tproc()
                        except Exception:
                            logger.exception("failed to stop tProc after aborted stream_acquire round")
                    # Do any soc-specific post-round cleanup (mirrors AcquireMixin.finish_round)
                    soc.cleanup_round()

                round_bar.update(1)
                self.acquire_params['rounds_remaining'] -= 1
                # Round complete; snapshot raw buffers for this round (copy to freeze state,
                # since acc_buf is reused for the next round)
                round_raw = [buf.copy() for buf in self.acc_buf]
                if return_end_of_exp_raw:
                    all_rounds_raw.append(round_raw)
                yield {
                    'event': 'round-complete',
                    'round': round_index,
                    'round_raw': round_raw,
                }

        # Final event summarizing all rounds' raw data
        if return_end_of_exp_raw:
            self.rounds_buf = all_rounds_raw
            yield {
                'event': 'complete',
                'rounds_raw': all_rounds_raw,
            }

    def _stream_store(self, ii, ch, raw, count, new_points, nreads, norm_length, offset):
        """Write one packet of raw data for one readout channel into acc_buf and return the processed copy.

        Parameters
        ----------
        ii : int
            Index of the readout channel in this program.
        ch : int
            Readout channel number (used for error messages).
        raw : numpy.ndarray
            Raw accumulated data from the streamer, shape (new_points*nreads, 2).
        count : int
            Number of shots received before this packet.
        new_points : int
            Number of shots in this packet.
        nreads : int
            Readout triggers per shot for this channel.
        norm_length : int or None
            Readout window length to normalize by, or None to skip normalization.
        offset : float
            IQ offset to subtract after normalization.

        Returns
        -------
        numpy.ndarray
            Float array of shape (new_points, nreads, 2).
        """
        # Expect flat shape (new_points * nreads, 2). A mismatch usually means the program fires a
        # different number of readout triggers per shot than ro_chs[ch]['trigs'] says.
        if raw.shape[0] != new_points * nreads:
            raise RuntimeError(
                "data size mismatch on readout ch %d: new_points=%d, reads_per_shot=%d, data shape %s. "
                "Check that the number of triggers per shot matches the program (see set_reads_per_shot())."
                % (ch, new_points, nreads, raw.shape))
        # Assign into preallocated buffer (reshape gives a view of the contiguous buffer in the
        # same flat shape as the raw data, so this writes into acc_buf in place)
        self.acc_buf[ii].reshape((-1, 2))[count*nreads:(count+new_points)*nreads] = raw
        # Reshape partial to (new_points, nreads, 2); astype makes a float copy, so the
        # in-place normalization below doesn't touch acc_buf or the raw data
        partial = raw.reshape(new_points, nreads, 2).astype(float)
        if norm_length is not None:
            # length normalization: divide by readout length (accumulated sum -> mean per sample)
            partial /= norm_length
            # subtract the per-sample DC offset (0 if remove_offset=False)
            partial -= offset
        return partial


__all__ = ["StreamingAcquireMixin"]
