------------------------ MODULE AsyncTransfer ------------------------
EXTENDS Naturals, Sequences, TLC

CONSTANTS MaxTotalIo, MaxBgIo, MaxTotalDma, MaxBgDma, BounceSlots, MaxEpoch, MaxQueue
VARIABLE state

Phases == 0..4
IDLE == 0
RUNNING == 1
DRAINING == 2
STOPPED == 3
FAILED_DRAIN == 4

Initial ==
    [phase |-> IDLE,
     activeEpoch |-> 0,
     qIo |-> 0,
     qDma |-> 0,
     inDemIo |-> 0,
     inBgIo |-> 0,
     inDemDma |-> 0,
     inBgDma |-> 0,
     bInIo |-> 0,
     bQDma |-> 0,
     bInDma |-> 0,
     freeBounce |-> BounceSlots,
     canRelease |-> 1,
     faultedDma |-> 0,
     unflushedIo |-> 0,
     hwSignaledFaulted |-> 0]

Init == state = Initial

CanReleaseFor(st) ==
    IF st.phase \in {IDLE, STOPPED}
       /\ st.inDemIo = 0 /\ st.inBgIo = 0
       /\ st.inDemDma = 0 /\ st.inBgDma = 0
    THEN 1 ELSE 0

WithRelease(st) == [st EXCEPT !.canRelease = CanReleaseFor(st)]

Start(before, after) ==
    /\ before.phase = IDLE
    /\ after = WithRelease([before EXCEPT !.phase = RUNNING])

Enqueue(before, after) ==
    /\ before.phase = RUNNING
    /\ before.qIo + before.qDma < MaxQueue
    /\ \/ after = WithRelease([before EXCEPT !.qIo = @ + 1])
       \/ after = WithRelease([before EXCEPT !.qDma = @ + 1])
       \/ after = before

CancelEpoch(before, after) ==
    /\ before.phase = RUNNING
    /\ \E nextEp \in (before.activeEpoch + 1)..MaxEpoch,
          dropIo \in 0..before.qIo,
          dropDma \in 0..before.qDma :
          \E retBounce \in 0..before.bQDma :
            /\ retBounce <= dropDma
            /\ (before.bQDma - retBounce) <= (before.qDma - dropDma)
            /\ after = WithRelease([before EXCEPT
                  !.activeEpoch = nextEp,
                  !.qIo = @ - dropIo,
                  !.qDma = @ - dropDma,
                  !.bQDma = @ - retBounce,
                  !.freeBounce = @ + retBounce])

DispatchIo(before, after) ==
    /\ before.phase = RUNNING
    /\ before.qIo > 0
    /\ before.inDemIo + before.inBgIo < MaxTotalIo
    /\ \E isBg \in BOOLEAN, takeBounce \in 0..1 :
          /\ (~isBg \/ before.inBgIo < MaxBgIo)
          /\ takeBounce <= before.freeBounce
          /\ after = WithRelease([before EXCEPT
                !.qIo = @ - 1,
                !.inDemIo = @ + IF isBg THEN 0 ELSE 1,
                !.inBgIo = @ + IF isBg THEN 1 ELSE 0,
                !.bInIo = @ + takeBounce,
                !.freeBounce = @ - takeBounce,
                !.unflushedIo = @ + 1])

FlushIo(before, after) ==
    /\ before.phase \in {RUNNING, DRAINING}
    /\ before.unflushedIo > 0
    /\ \E flushed \in 1..before.unflushedIo :
          after = WithRelease([before EXCEPT !.unflushedIo = @ - flushed])

DispatchDma(before, after) ==
    /\ before.phase = RUNNING
    /\ before.qDma > 0
    /\ before.inDemDma + before.inBgDma < MaxTotalDma
    /\ \E isBg \in BOOLEAN, hasBounce \in 0..1 :
          /\ (~isBg \/ before.inBgDma < MaxBgDma)
          /\ hasBounce <= before.bQDma
          /\ (before.bQDma - hasBounce) <= (before.qDma - 1)
          /\ after = WithRelease([before EXCEPT
                !.qDma = @ - 1,
                !.inDemDma = @ + IF isBg THEN 0 ELSE 1,
                !.inBgDma = @ + IF isBg THEN 1 ELSE 0,
                !.bQDma = @ - hasBounce,
                !.bInDma = @ + hasBounce])

CompleteIo(before, after) ==
    /\ before.phase \in {RUNNING, DRAINING, FAILED_DRAIN}
    /\ \E isBg \in BOOLEAN, promoteDma \in BOOLEAN, hasBounce \in 0..1, wasUnflushed \in 0..1 :
          /\ IF isBg THEN before.inBgIo > 0 ELSE before.inDemIo > 0
          /\ hasBounce <= before.bInIo
          /\ (before.bInIo - hasBounce) <= (before.inDemIo + before.inBgIo - 1)
          /\ wasUnflushed <= before.unflushedIo
          /\ (before.unflushedIo - wasUnflushed) <= (before.inDemIo + before.inBgIo - 1)
          /\ (wasUnflushed = 1 => ~promoteDma)
          /\ (promoteDma => before.phase = RUNNING /\ before.qDma < MaxQueue + MaxTotalIo)
          /\ after = WithRelease([before EXCEPT
                !.inDemIo = @ - IF isBg THEN 0 ELSE 1,
                !.inBgIo = @ - IF isBg THEN 1 ELSE 0,
                !.bInIo = @ - hasBounce,
                !.unflushedIo = @ - wasUnflushed,
                !.qDma = @ + IF promoteDma THEN 1 ELSE 0,
                !.bQDma = @ + IF promoteDma THEN hasBounce ELSE 0,
                !.freeBounce = @ + IF promoteDma THEN 0 ELSE hasBounce])

CompleteDma(before, after) ==
    /\ before.phase \in {RUNNING, DRAINING, FAILED_DRAIN}
    /\ \E isBg \in BOOLEAN, hasBounce \in 0..1, wasFaulted \in 0..1, wasHwSignaled \in 0..1 :
          /\ IF isBg THEN before.inBgDma > 0 ELSE before.inDemDma > 0
          /\ hasBounce <= before.bInDma
          /\ (before.bInDma - hasBounce) <= (before.inDemDma + before.inBgDma - 1)
          /\ wasFaulted <= before.faultedDma
          /\ (before.faultedDma - wasFaulted) <= (before.inDemDma + before.inBgDma - 1)
          /\ wasHwSignaled <= wasFaulted
          /\ wasHwSignaled <= before.hwSignaledFaulted
          /\ (before.hwSignaledFaulted - wasHwSignaled) <= (before.faultedDma - wasFaulted)
          /\ after = WithRelease([before EXCEPT
                !.inDemDma = @ - IF isBg THEN 0 ELSE 1,
                !.inBgDma = @ - IF isBg THEN 1 ELSE 0,
                !.bInDma = @ - hasBounce,
                !.freeBounce = @ + hasBounce,
                !.faultedDma = @ - wasFaulted,
                !.hwSignaledFaulted = @ - wasHwSignaled])

MarkDmaFaulted(before, after) ==
    /\ before.phase \in {RUNNING, DRAINING}
    /\ before.faultedDma < before.inDemDma + before.inBgDma
    /\ \E hwSignaled \in 0..1 :
          after = WithRelease([before EXCEPT
                !.faultedDma = @ + 1,
                !.hwSignaledFaulted = @ + hwSignaled])

BeginDrain(before, after) ==
    \/ /\ before.phase = IDLE
       /\ after = WithRelease([before EXCEPT !.phase = STOPPED])
    \/ /\ before.phase = RUNNING
       /\ after = WithRelease([before EXCEPT
             !.phase = DRAINING,
             !.qIo = 0,
             !.qDma = 0,
             !.bQDma = 0,
             !.freeBounce = @ + before.bQDma])

FinishDrainOk(before, after) ==
    /\ before.phase = DRAINING
    /\ before.inDemIo = 0 /\ before.inBgIo = 0
    /\ before.inDemDma = 0 /\ before.inBgDma = 0
    /\ before.unflushedIo = 0
    /\ before.faultedDma = 0 /\ before.hwSignaledFaulted = 0
    /\ before.freeBounce = BounceSlots
    /\ after = WithRelease([before EXCEPT !.phase = STOPPED])

FinishDrainFail(before, after) ==
    /\ before.phase = DRAINING
    /\ after = WithRelease([before EXCEPT !.phase = FAILED_DRAIN])

Step(before, after) ==
    \/ Start(before, after)
    \/ Enqueue(before, after)
    \/ CancelEpoch(before, after)
    \/ DispatchIo(before, after)
    \/ DispatchDma(before, after)
    \/ CompleteIo(before, after)
    \/ CompleteDma(before, after)
    \/ BeginDrain(before, after)
    \/ FinishDrainOk(before, after)
    \/ FinishDrainFail(before, after)
    \/ MarkDmaFaulted(before, after)
    \/ FlushIo(before, after)

Next == Step(state, state') \/ UNCHANGED state

WellTyped(st) ==
    /\ st.phase \in Phases
    /\ st.activeEpoch \in 0..MaxEpoch
    /\ st.qIo \in 0..(MaxQueue + MaxTotalIo)
    /\ st.qDma \in 0..(MaxQueue + MaxTotalIo)
    /\ st.inDemIo \in 0..MaxTotalIo
    /\ st.inBgIo \in 0..MaxTotalIo
    /\ st.inDemDma \in 0..MaxTotalDma
    /\ st.inBgDma \in 0..MaxTotalDma
    /\ st.bInIo \in 0..BounceSlots
    /\ st.bQDma \in 0..BounceSlots
    /\ st.bInDma \in 0..BounceSlots
    /\ st.freeBounce \in 0..BounceSlots
    /\ st.canRelease \in 0..1
    /\ st.faultedDma \in 0..MaxTotalDma
    /\ st.unflushedIo \in 0..MaxTotalIo
    /\ st.hwSignaledFaulted \in 0..MaxTotalDma

NoUnmapWhileInflightAt(st) ==
    (st.inDemIo + st.inBgIo + st.inDemDma + st.inBgDma > 0) => st.canRelease = 0

FailedDrainRetainsResourcesAt(st) ==
    st.phase = FAILED_DRAIN => st.canRelease = 0

StoppedHasZeroInflightAt(st) ==
    st.phase = STOPPED =>
        /\ st.inDemIo = 0 /\ st.inBgIo = 0
        /\ st.inDemDma = 0 /\ st.inBgDma = 0
        /\ st.unflushedIo = 0
        /\ st.faultedDma = 0
        /\ st.hwSignaledFaulted = 0
        /\ st.qIo = 0 /\ st.qDma = 0
        /\ st.freeBounce = BounceSlots

BoundedHardwareDepthAt(st) ==
    /\ st.inBgIo <= MaxBgIo
    /\ st.inBgDma <= MaxBgDma
    /\ st.inDemIo + st.inBgIo <= MaxTotalIo
    /\ st.inDemDma + st.inBgDma <= MaxTotalDma

BounceSlotConservationAt(st) ==
    /\ st.freeBounce + st.bInIo + st.bQDma + st.bInDma = BounceSlots
    /\ st.bInIo <= st.inDemIo + st.inBgIo
    /\ st.bQDma <= st.qDma
    /\ st.bInDma <= st.inDemDma + st.inBgDma

DrainingHasEmptyQueuesAt(st) ==
    st.phase = DRAINING => (st.qIo = 0 /\ st.qDma = 0 /\ st.bQDma = 0)

CanReleaseExactAt(st) ==
    st.canRelease = CanReleaseFor(st)

FaultedDmaRetainsOwnershipAt(st) ==
    /\ st.faultedDma <= st.inDemDma + st.inBgDma
    /\ st.faultedDma > 0 => st.canRelease = 0
    /\ st.phase = STOPPED => st.faultedDma = 0

UnflushedIoBoundedAt(st) ==
    /\ st.unflushedIo <= st.inDemIo + st.inBgIo
    /\ st.unflushedIo > 0 => st.canRelease = 0
    /\ st.phase = STOPPED => st.unflushedIo = 0

HwSignaledFaultedSafeAt(st) ==
    /\ st.hwSignaledFaulted <= st.faultedDma
    /\ st.hwSignaledFaulted > 0 => st.canRelease = 0
    /\ st.phase = STOPPED => st.hwSignaledFaulted = 0

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ NoUnmapWhileInflightAt(st)
    /\ FailedDrainRetainsResourcesAt(st)
    /\ StoppedHasZeroInflightAt(st)
    /\ BoundedHardwareDepthAt(st)
    /\ BounceSlotConservationAt(st)
    /\ DrainingHasEmptyQueuesAt(st)
    /\ CanReleaseExactAt(st)
    /\ FaultedDmaRetainsOwnershipAt(st)
    /\ UnflushedIoBoundedAt(st)
    /\ HwSignaledFaultedSafeAt(st)

TypeOK == WellTyped(state)
NoUnmapWhileInflight == NoUnmapWhileInflightAt(state)
FailedDrainRetainsResources == FailedDrainRetainsResourcesAt(state)
StoppedHasZeroInflight == StoppedHasZeroInflightAt(state)
BoundedHardwareDepth == BoundedHardwareDepthAt(state)
BounceSlotConservation == BounceSlotConservationAt(state)
DrainingHasEmptyQueues == DrainingHasEmptyQueuesAt(state)
CanReleaseExact == CanReleaseExactAt(state)
FaultedDmaRetainsOwnership == FaultedDmaRetainsOwnershipAt(state)
UnflushedIoBounded == UnflushedIoBoundedAt(state)
HwSignaledFaultedSafe == HwSignaledFaultedSafeAt(state)

Projection(st) ==
    <<st.phase, st.activeEpoch, st.qIo, st.qDma,
      st.inDemIo, st.inBgIo, st.inDemDma, st.inBgDma,
      st.bInIo, st.bQDma, st.bInDma, st.freeBounce, st.canRelease,
      st.faultedDma, st.unflushedIo, st.hwSignaledFaulted>>

Decode(v) ==
    [phase |-> v[1],
     activeEpoch |-> v[2],
     qIo |-> v[3],
     qDma |-> v[4],
     inDemIo |-> v[5],
     inBgIo |-> v[6],
     inDemDma |-> v[7],
     inBgDma |-> v[8],
     bInIo |-> v[9],
     bQDma |-> v[10],
     bInDma |-> v[11],
     freeBounce |-> v[12],
     canRelease |-> v[13],
     faultedDma |-> v[14],
     unflushedIo |-> v[15],
     hwSignaledFaulted |-> v[16]]

ObservedState(v) == Decode(v)

ActionMatches(before, kind, after) ==
    \/ /\ kind = 1 /\ Start(before, after)
    \/ /\ kind = 2 /\ Enqueue(before, after)
    \/ /\ kind = 3 /\ CancelEpoch(before, after)
    \/ /\ kind = 4 /\ DispatchIo(before, after)
    \/ /\ kind = 5 /\ DispatchDma(before, after)
    \/ /\ kind = 6 /\ CompleteIo(before, after)
    \/ /\ kind = 7 /\ CompleteDma(before, after)
    \/ /\ kind = 8 /\ BeginDrain(before, after)
    \/ /\ kind = 9 /\ FinishDrainOk(before, after)
    \/ /\ kind = 10 /\ FinishDrainFail(before, after)
    \/ /\ kind = 11 /\ MarkDmaFaulted(before, after)
    \/ /\ kind = 12 /\ FlushIo(before, after)

AllowedEdge(edge) ==
    LET before == ObservedState(edge[1])
        kind == edge[2][1]
        after == ObservedState(edge[3])
    IN /\ Projection(before) = edge[1]
       /\ Projection(after) = edge[3]
       /\ ObservedSafe(before)
       /\ ObservedSafe(after)
       /\ ActionMatches(before, kind, after)

Spec == Init /\ [][Next]_state
=============================================================================
