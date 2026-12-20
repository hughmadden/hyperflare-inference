------------------------- MODULE CopyEngineGate -------------------------
EXTENDS Naturals, Sequences

CONSTANTS MaxPeers, MaxOffload, MaxUrgentStreak, MaxBackgroundStreak, MaxBgDeferrals
VARIABLE state

PeerTurn == 0
UrgentTurn == 1
BackgroundTurn == 2

UrgentPrio == 0
BackgroundPrio == 1

Min(a, b) == IF a <= b THEN a ELSE b
BoolInt(b) == IF b THEN 1 ELSE 0
IntBool(i) == i = 1

OffloadActive(st) == st.urgentActive + st.bgActive

Initial == [
    peerActive |-> 0,
    peerWaiting |-> 0,
    urgentActive |-> 0,
    bgActive |-> 0,
    urgentWaiting |-> 0,
    bgWaiting |-> 0,
    bgUrgent |-> FALSE,
    urgentPeerStreak |-> 0,
    bgPeerStreak |-> 0,
    bgDeferrals |-> 0,
    turn |-> PeerTurn,
    waveRemaining |-> 0,
    poisoned |-> FALSE,
    unconfirmedPeerLive |-> FALSE
]
Init == state = Initial

BackgroundStreakLimit(st) ==
    IF st.bgUrgent THEN MaxUrgentStreak ELSE MaxBackgroundStreak

BgDeferralLimit(st) ==
    IF st.bgUrgent THEN 1 ELSE MaxBgDeferrals

UrgentReadyForWave(st) ==
    st.urgentWaiting > 0 /\ st.urgentPeerStreak >= MaxUrgentStreak

BackgroundReadyForWave(st) ==
    st.bgWaiting > 0 /\ st.bgPeerStreak >= BackgroundStreakLimit(st)

BackgroundAgedOut(st) ==
    st.bgWaiting > 0 /\ st.bgDeferrals >= BgDeferralLimit(st)

ArmUrgentWave(st, bgReady) ==
    [st EXCEPT !.turn = UrgentTurn,
               !.waveRemaining = st.urgentWaiting,
               !.urgentPeerStreak = 0,
               !.bgDeferrals = IF bgReady
                               THEN Min(st.bgDeferrals + 1, MaxBgDeferrals)
                               ELSE st.bgDeferrals]

ArmBackgroundWave(st) ==
    [st EXCEPT !.turn = BackgroundTurn,
               !.waveRemaining = st.bgWaiting,
               !.urgentPeerStreak = 0,
               !.bgPeerStreak = 0,
               !.bgDeferrals = 0]

MaybeArmOffloadWave(st) ==
    IF st.poisoned \/ st.peerActive > 0 \/ OffloadActive(st) > 0 \/ st.turn # PeerTurn
    THEN st
    ELSE LET urgentReady == UrgentReadyForWave(st)
             bgReady == BackgroundReadyForWave(st)
             bgAgedOut == BackgroundAgedOut(st)
         IN IF urgentReady THEN
                IF bgReady /\ bgAgedOut
                THEN ArmBackgroundWave(st)
                ELSE ArmUrgentWave(st, bgReady)
            ELSE IF (bgReady /\ st.urgentWaiting = 0) \/ (bgAgedOut /\ st.peerWaiting = 0)
                 THEN ArmBackgroundWave(st)
                 ELSE st

PeerNeedsWait(st) ==
    \/ OffloadActive(st) > 0
    \/ /\ st.peerActive = 0
       /\ st.turn # PeerTurn
       /\ st.waveRemaining > 0

OffloadMustWait(st, prio) ==
    IF st.peerActive > 0 THEN TRUE
    ELSE IF prio = UrgentPrio THEN
        (st.turn = BackgroundTurn /\ st.waveRemaining > 0)
        \/ (st.peerWaiting > 0 /\ ~(st.turn = UrgentTurn /\ st.waveRemaining > 0))
    ELSE
        IF st.urgentActive > 0 THEN TRUE
        ELSE IF st.turn = BackgroundTurn /\ st.waveRemaining > 0 THEN FALSE
        ELSE st.turn = UrgentTurn \/ st.peerWaiting > 0 \/ st.urgentWaiting > 0

DecWaiting(st, prio) ==
    IF prio = UrgentPrio THEN
        LET nextW == st.urgentWaiting - 1
        IN [st EXCEPT !.urgentWaiting = nextW,
                      !.urgentPeerStreak = IF nextW = 0 THEN 0 ELSE st.urgentPeerStreak]
    ELSE
        LET nextW == st.bgWaiting - 1
        IN [st EXCEPT !.bgWaiting = nextW,
                      !.bgPeerStreak = IF nextW = 0 THEN 0 ELSE st.bgPeerStreak,
                      !.bgDeferrals = IF nextW = 0 THEN 0 ELSE st.bgDeferrals]

EnterPeerState(st) ==
    [st EXCEPT !.turn = PeerTurn,
               !.urgentPeerStreak = IF st.urgentWaiting > 0
                                    THEN Min(st.urgentPeerStreak + 1, MaxUrgentStreak)
                                    ELSE 0,
               !.bgPeerStreak = IF st.bgWaiting > 0
                                THEN Min(st.bgPeerStreak + 1, MaxBackgroundStreak)
                                ELSE 0,
               !.bgDeferrals = IF st.bgWaiting > 0 THEN st.bgDeferrals ELSE 0,
               !.peerActive = @ + 1]

TakeOffloadLease(st, prio) ==
    LET consumesWave ==
            (prio = UrgentPrio /\ st.turn = UrgentTurn /\ st.waveRemaining > 0)
            \/ (prio = BackgroundPrio /\ st.turn = BackgroundTurn /\ st.waveRemaining > 0)
        base ==
            IF consumesWave THEN
                [st EXCEPT !.waveRemaining = @ - 1,
                           !.turn = IF st.waveRemaining = 1 THEN PeerTurn ELSE st.turn]
            ELSE IF prio = UrgentPrio THEN
                [st EXCEPT !.urgentPeerStreak = 0,
                           !.bgDeferrals = IF st.bgWaiting > 0
                                           THEN Min(st.bgDeferrals + 1, MaxBgDeferrals)
                                           ELSE st.bgDeferrals]
            ELSE
                [st EXCEPT !.bgPeerStreak = 0,
                           !.bgDeferrals = 0]
    IN IF prio = UrgentPrio
       THEN [base EXCEPT !.urgentActive = @ + 1]
       ELSE [base EXCEPT !.bgActive = @ + 1]

PeerEnterImmediate(before, after) ==
    /\ ~before.poisoned
    /\ LET armed == MaybeArmOffloadWave(before)
       IN /\ armed.peerActive + armed.peerWaiting < MaxPeers
          /\ ~PeerNeedsWait(armed)
          /\ after = EnterPeerState(armed)

PeerWaitStart(before, after) ==
    /\ ~before.poisoned
    /\ LET armed == MaybeArmOffloadWave(before)
       IN /\ armed.peerActive + armed.peerWaiting < MaxPeers
          /\ PeerNeedsWait(armed)
          /\ after = [armed EXCEPT !.peerWaiting = @ + 1]

PeerWakeAndEnter(before, after) ==
    /\ ~before.poisoned
    /\ before.peerWaiting > 0
    /\ ~PeerNeedsWait(before)
    /\ after = EnterPeerState([before EXCEPT !.peerWaiting = @ - 1])

PeerWaitTimeout(before, after) ==
    /\ ~before.poisoned
    /\ before.peerWaiting > 0
    /\ PeerNeedsWait(before)
    /\ after = [before EXCEPT !.peerWaiting = @ - 1]

PeerExitWithCredits(before, after, extraBgCredits) ==
    /\ before.peerActive > 0
    /\ extraBgCredits \in 0..MaxBackgroundStreak
    /\ (before.peerActive > 1 \/ before.poisoned \/ before.bgWaiting = 0) => extraBgCredits = 0
    /\ LET dec == [before EXCEPT !.peerActive = @ - 1]
       IN IF dec.peerActive > 0 \/ dec.poisoned
          THEN after = dec
          ELSE LET credited ==
                       IF dec.bgWaiting > 0 /\ extraBgCredits > 0
                       THEN [dec EXCEPT !.bgPeerStreak = Min(@ + extraBgCredits, MaxBackgroundStreak)]
                       ELSE dec
                   armed == MaybeArmOffloadWave(credited)
               IN IF armed # credited
                  THEN after = armed
                  ELSE IF credited.urgentWaiting = 0 /\ credited.bgWaiting = 0 /\ credited.waveRemaining = 0
                       THEN after = [credited EXCEPT !.turn = PeerTurn]
                       ELSE after = credited

PeerExit(before, after) ==
    \E extraBgCredits \in 0..MaxBackgroundStreak :
        PeerExitWithCredits(before, after, extraBgCredits)

OffloadEnterImmediate(before, after, prio) ==
    /\ ~before.poisoned
    /\ prio \in {UrgentPrio, BackgroundPrio}
    /\ OffloadActive(before) + before.urgentWaiting + before.bgWaiting < MaxOffload
    /\ ~OffloadMustWait(before, prio)
    /\ after = TakeOffloadLease(before, prio)

OffloadWaitStart(before, after, prio) ==
    /\ ~before.poisoned
    /\ prio \in {UrgentPrio, BackgroundPrio}
    /\ OffloadActive(before) + before.urgentWaiting + before.bgWaiting < MaxOffload
    /\ OffloadMustWait(before, prio)
    /\ after = IF prio = UrgentPrio
               THEN [before EXCEPT !.urgentWaiting = @ + 1]
               ELSE [before EXCEPT !.bgWaiting = @ + 1]

OffloadWakeAndEnter(before, after, prio) ==
    /\ ~before.poisoned
    /\ prio \in {UrgentPrio, BackgroundPrio}
    /\ (IF prio = UrgentPrio THEN before.urgentWaiting > 0 ELSE before.bgWaiting > 0)
    /\ ~OffloadMustWait(before, prio)
    /\ after = TakeOffloadLease(DecWaiting(before, prio), prio)

\* The rank reports queued inbound work or detachment of its executing capture.
BackgroundInterrupted(before, after, rankInterrupted) ==
    /\ rankInterrupted
    /\ ~before.poisoned
    /\ before.bgWaiting > 0
    /\ OffloadMustWait(before, BackgroundPrio)
    /\ after = DecWaiting(before, BackgroundPrio)

EarnedCaptureSuspends(before, after) ==
    /\ ~before.poisoned /\ before.bgWaiting > 0
    /\ OffloadMustWait(before, BackgroundPrio)
    /\ after = before

CancelCaptureWait(before, after) ==
    /\ before.bgWaiting > 0
    /\ LET dec == DecWaiting(before, BackgroundPrio)
           slots == Min(dec.waveRemaining, dec.bgWaiting)
       IN after = IF dec.turn = BackgroundTurn
                  THEN [dec EXCEPT !.waveRemaining = slots,
                                   !.turn = IF slots = 0 THEN PeerTurn ELSE BackgroundTurn]
                  ELSE dec

SiblingInCaptureWave(before, after, queued) ==
    /\ ~before.poisoned /\ before.turn = BackgroundTurn
    /\ ~OffloadMustWait(before, BackgroundPrio)
    /\ IF queued THEN before.urgentWaiting > 0
       ELSE OffloadActive(before) + before.urgentWaiting + before.bgWaiting < MaxOffload
    /\ LET base == IF queued THEN DecWaiting(before, UrgentPrio) ELSE before
       IN after = [base EXCEPT !.bgActive = @ + 1]

OffloadTryReject(before, after, prio) ==
    /\ ~before.poisoned
    /\ prio \in {UrgentPrio, BackgroundPrio}
    /\ OffloadMustWait(before, prio)
    /\ after = before

OffloadExit(before, after, prio) ==
    /\ prio \in {UrgentPrio, BackgroundPrio}
    /\ IF prio = UrgentPrio
       THEN /\ before.urgentActive > 0
            /\ LET dec == [before EXCEPT !.urgentActive = @ - 1]
               IN after = IF dec.urgentActive = 0
                             /\ ~dec.poisoned
                             /\ dec.peerActive = 0
                             /\ dec.peerWaiting = 0
                             /\ dec.turn = PeerTurn
                             /\ BackgroundAgedOut(dec)
                          THEN ArmBackgroundWave(dec)
                          ELSE dec
       ELSE /\ before.bgActive > 0
            /\ after = [before EXCEPT !.bgActive = @ - 1]

ToggleBgUrgent(before, after, urgent) ==
    /\ ~before.poisoned
    /\ urgent \in BOOLEAN
    /\ before.bgUrgent # urgent
    /\ LET updated == [before EXCEPT !.bgUrgent = urgent]
       IN after = IF urgent THEN MaybeArmOffloadWave(updated) ELSE updated

Poison(before, after) ==
    /\ ~before.poisoned
    /\ after = [before EXCEPT !.poisoned = TRUE,
                              !.unconfirmedPeerLive = before.unconfirmedPeerLive
                                  \/ before.peerActive > 0
                                  \/ OffloadActive(before) = 0,
                              !.turn = PeerTurn,
                              !.waveRemaining = 0]

PeerAbortPoisoned(before, after) ==
    /\ before.poisoned
    /\ before.peerWaiting > 0
    /\ after = [before EXCEPT !.peerWaiting = @ - 1]

OffloadAbortPoisoned(before, after, prio) ==
    /\ before.poisoned
    /\ prio \in {UrgentPrio, BackgroundPrio}
    /\ (IF prio = UrgentPrio THEN before.urgentWaiting > 0 ELSE before.bgWaiting > 0)
    /\ after = DecWaiting(before, prio)

PoisonedReject(before, after) ==
    /\ before.poisoned
    /\ after = before

Next == PeerEnterImmediate(state, state')
     \/ PeerWaitStart(state, state')
     \/ PeerWakeAndEnter(state, state')
     \/ PeerWaitTimeout(state, state')
     \/ PeerExit(state, state')
     \/ (\E prio \in {UrgentPrio, BackgroundPrio} : OffloadEnterImmediate(state, state', prio))
     \/ (\E prio \in {UrgentPrio, BackgroundPrio} : OffloadWaitStart(state, state', prio))
     \/ (\E prio \in {UrgentPrio, BackgroundPrio} : OffloadWakeAndEnter(state, state', prio))
     \/ BackgroundInterrupted(state, state', TRUE)
     \/ EarnedCaptureSuspends(state, state')
     \/ CancelCaptureWait(state, state')
     \/ (\E queued \in BOOLEAN : SiblingInCaptureWave(state, state', queued))
     \/ (\E prio \in {UrgentPrio, BackgroundPrio} : OffloadTryReject(state, state', prio))
     \/ (\E prio \in {UrgentPrio, BackgroundPrio} : OffloadExit(state, state', prio))
     \/ (\E urgent \in BOOLEAN : ToggleBgUrgent(state, state', urgent))
     \/ Poison(state, state')
     \/ PeerAbortPoisoned(state, state')
     \/ (\E prio \in {UrgentPrio, BackgroundPrio} : OffloadAbortPoisoned(state, state', prio))
     \/ PoisonedReject(state, state')

WellTyped(st) ==
    /\ st.peerActive \in 0..MaxPeers
    /\ st.peerWaiting \in 0..MaxPeers
    /\ st.peerActive + st.peerWaiting <= MaxPeers
    /\ st.urgentActive \in 0..MaxOffload
    /\ st.bgActive \in 0..MaxOffload
    /\ st.urgentWaiting \in 0..MaxOffload
    /\ st.bgWaiting \in 0..MaxOffload
    /\ OffloadActive(st) + st.urgentWaiting + st.bgWaiting <= MaxOffload
    /\ st.bgUrgent \in BOOLEAN
    /\ st.urgentPeerStreak \in 0..MaxUrgentStreak
    /\ st.bgPeerStreak \in 0..MaxBackgroundStreak
    /\ st.bgDeferrals \in 0..MaxBgDeferrals
    /\ st.urgentWaiting = 0 => st.urgentPeerStreak = 0
    /\ st.bgWaiting = 0 => (st.bgPeerStreak = 0 /\ st.bgDeferrals = 0)
    /\ st.turn \in {PeerTurn, UrgentTurn, BackgroundTurn}
    /\ st.waveRemaining \in 0..MaxOffload
    /\ st.poisoned \in BOOLEAN
    /\ st.unconfirmedPeerLive \in BOOLEAN

MutualExclusionAt(st) ==
    ~(st.peerActive > 0 /\ OffloadActive(st) > 0)

UnconfirmedPeerExcludesOffloadAt(st) ==
    st.unconfirmedPeerLive => OffloadActive(st) = 0

PoisonedHasNoWaveAt(st) ==
    st.poisoned => (st.turn = PeerTurn /\ st.waveRemaining = 0)

OffloadWaveDrainableAt(st) ==
    /\ st.turn = UrgentTurn =>
        /\ ~st.poisoned
        /\ st.waveRemaining > 0
        /\ st.waveRemaining <= st.urgentWaiting
        /\ st.peerActive = 0
    /\ st.turn = BackgroundTurn =>
        /\ ~st.poisoned
        /\ st.waveRemaining > 0
        /\ st.waveRemaining <= st.bgWaiting
        /\ st.peerActive = 0
    /\ st.turn = PeerTurn => st.waveRemaining = 0

ProgressAvailableAt(st) ==
    (st.peerWaiting > 0 \/ st.urgentWaiting > 0 \/ st.bgWaiting > 0) =>
        IF st.poisoned THEN TRUE
        ELSE
            \/ st.peerActive > 0
            \/ OffloadActive(st) > 0
            \/ (st.peerWaiting > 0 /\ ~PeerNeedsWait(st))
            \/ (st.urgentWaiting > 0 /\ ~OffloadMustWait(st, UrgentPrio))
            \/ (st.bgWaiting > 0 /\ ~OffloadMustWait(st, BackgroundPrio))

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ MutualExclusionAt(st)
    /\ UnconfirmedPeerExcludesOffloadAt(st)
    /\ PoisonedHasNoWaveAt(st)
    /\ OffloadWaveDrainableAt(st)
    /\ ProgressAvailableAt(st)

TypeOK == WellTyped(state)
MutualExclusion == MutualExclusionAt(state)
UnconfirmedPeerExcludesOffload == UnconfirmedPeerExcludesOffloadAt(state)
PoisonedHasNoWave == PoisonedHasNoWaveAt(state)
OffloadWaveDrainable == OffloadWaveDrainableAt(state)
ProgressAvailable == ProgressAvailableAt(state)

Projection(st) == <<
    st.peerActive,
    st.peerWaiting,
    st.urgentActive,
    st.bgActive,
    st.urgentWaiting,
    st.bgWaiting,
    BoolInt(st.bgUrgent),
    st.urgentPeerStreak,
    st.bgPeerStreak,
    st.bgDeferrals,
    st.turn,
    st.waveRemaining,
    BoolInt(st.poisoned),
    BoolInt(st.unconfirmedPeerLive)
>>

Decode(v) == [
    peerActive |-> v[1],
    peerWaiting |-> v[2],
    urgentActive |-> v[3],
    bgActive |-> v[4],
    urgentWaiting |-> v[5],
    bgWaiting |-> v[6],
    bgUrgent |-> IntBool(v[7]),
    urgentPeerStreak |-> v[8],
    bgPeerStreak |-> v[9],
    bgDeferrals |-> v[10],
    turn |-> v[11],
    waveRemaining |-> v[12],
    poisoned |-> IntBool(v[13]),
    unconfirmedPeerLive |-> IntBool(v[14])
]

ObservedState(v) == Decode(v)

AllowedEdge(edge) ==
    LET before == Decode(edge[1])
        action == edge[2]
        after == Decode(edge[3])
    IN /\ Projection(before) = edge[1]
       /\ Projection(after) = edge[3]
       /\ ObservedSafe(before)
       /\ ObservedSafe(after)
       /\ CASE action[1] = 1 -> PeerEnterImmediate(before, after)
         [] action[1] = 2 -> PeerWaitStart(before, after)
         [] action[1] = 3 -> PeerWakeAndEnter(before, after)
         [] action[1] = 4 -> PeerWaitTimeout(before, after)
         [] action[1] = 5 -> PeerExitWithCredits(before, after, action[2])
         [] action[1] = 6 -> OffloadEnterImmediate(before, after, action[2])
         [] action[1] = 7 -> OffloadWaitStart(before, after, action[2])
         [] action[1] = 8 -> OffloadWakeAndEnter(before, after, action[2])
         [] action[1] = 9 -> OffloadTryReject(before, after, action[2])
         [] action[1] = 10 -> OffloadExit(before, after, action[2])
         [] action[1] = 11 -> ToggleBgUrgent(before, after, IntBool(action[2]))
         [] action[1] = 12 -> Poison(before, after)
         [] action[1] = 13 -> PeerAbortPoisoned(before, after)
         [] action[1] = 14 -> OffloadAbortPoisoned(before, after, action[2])
         [] action[1] = 15 -> PoisonedReject(before, after)
         [] action[1] = 16 -> BackgroundInterrupted(before, after, IntBool(action[2]))
         [] action[1] = 17 -> CancelCaptureWait(before, after)
         [] action[1] = 18 -> SiblingInCaptureWave(before, after, IntBool(action[2]))
         [] action[1] = 19 -> EarnedCaptureSuspends(before, after)
         [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
