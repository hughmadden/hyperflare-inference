--------------------------- MODULE KvMigration ---------------------------
EXTENDS Naturals, Integers, Sequences, FiniteSets

VARIABLE state

Pages == 0..7
DevicePages == {0, 1}
HostPages == {2, 3, 4, 5, 6, 7}
ColdHostPage == 2
AliasedPage == 4
CompactAliasPage == 5
CompactChainPages == {6, 7}

Bits(mask) == {p \in Pages : (mask \div (2 ^ p)) % 2 = 1}
Mask(ids) == (IF 0 \in ids THEN 1 ELSE 0)
           + (IF 1 \in ids THEN 2 ELSE 0)
           + (IF 2 \in ids THEN 4 ELSE 0)
           + (IF 3 \in ids THEN 8 ELSE 0)
           + (IF 4 \in ids THEN 16 ELSE 0)
           + (IF 5 \in ids THEN 32 ELSE 0)
           + (IF 6 \in ids THEN 64 ELSE 0)
           + (IF 7 \in ids THEN 128 ELSE 0)
MinOf(S) == CHOOSE x \in S : \A y \in S : x <= y

\* Initial state:
\* - `cold_cp` owns host page 2 and snapshot 0 aliased onto host page 4.
\* - `cp` owns device page 0 and snapshot 1 aliased onto host page 4.
\* - `anc_cp` -> `anc_child` is a warmer host-tier chain owning tail pages {6, 7};
\*   `anc_cp`'s snapshot 2 uniquely aliases host page 5, while `anc_child`'s
\*   snapshot 3 aliases host page 4. Compacting `anc_cp` transfers page 6 into
\*   `anc_child` (keeping {6, 7} live) and releases host page 5 into `migDst`.
\* - Pages {1, 3} are in `free_pages` (bitmask 10).
Initial == [
    done |-> 0,
    lastUse |-> 0,
    cpPage |-> 0,
    cpPins |-> 0,
    readerPin |-> 0,
    migDir |-> 0,
    migSrc |-> 0,
    migDst |-> 0,
    freeMask |-> 10,
    leakedMask |-> 0,
    badCommit |-> FALSE,
    coldAlive |-> 1,
    coldPinned |-> 0,
    coldLastUse |-> 0,
    ancAlive |-> 1,
    ancPinned |-> 0,
    ancLastUse |-> 0
]
Init == state = Initial

AliasedHostPages(st) ==
    IF st.ancAlive = 1 THEN {AliasedPage, CompactAliasPage} ELSE {AliasedPage}
UnaliasedHostFree(st) == (Bits(st.freeMask) \cap HostPages) \ AliasedHostPages(st)
UnaliasedDeviceFree(st) == (Bits(st.freeMask) \cap DevicePages) \ AliasedHostPages(st)

BeginDemote(before, after) ==
    /\ before.migDir = 0
    /\ before.cpPins = 0
    /\ before.lastUse <= before.done
    /\ before.cpPage \in DevicePages
    /\ UnaliasedHostFree(before) # {}
    /\ LET dst == MinOf(UnaliasedHostFree(before))
           unquiescent == before.lastUse > before.done \/ before.cpPins # 0
       IN after = [before EXCEPT
              !.migDir = 1,
              !.migSrc = before.cpPage,
              !.migDst = dst,
              !.cpPins = @ + 1,
              !.freeMask = Mask(Bits(before.freeMask) \ {dst}),
              !.badCommit = @ \/ unquiescent]

BeginDemoteCompactingHostSnapshot(before, after) ==
    /\ before.migDir = 0
    /\ before.cpPins = 0
    /\ before.lastUse <= before.done
    /\ before.cpPage \in DevicePages
    /\ UnaliasedHostFree(before) = {}
    /\ before.ancAlive = 1
    /\ before.ancPinned = 0
    /\ before.ancLastUse <= before.done
    /\ LET unquiescent == before.lastUse > before.done
                          \/ before.cpPins # 0
                          \/ before.ancPinned # 0
                          \/ before.ancLastUse > before.done
       IN after = [before EXCEPT
              !.migDir = 1,
              !.migSrc = before.cpPage,
              !.migDst = CompactAliasPage,
              !.cpPins = @ + 1,
              !.ancAlive = 0,
              !.ancPinned = 0,
              !.ancLastUse = 0,
              !.badCommit = @ \/ unquiescent]

BeginDemoteEvictingColdHost(before, after) ==
    /\ before.migDir = 0
    /\ before.cpPins = 0
    /\ before.lastUse <= before.done
    /\ before.cpPage \in DevicePages
    /\ UnaliasedHostFree(before) = {}
    /\ (before.ancAlive = 0 \/ before.ancPinned = 1 \/ before.ancLastUse > before.done)
    /\ before.coldAlive = 1
    /\ before.coldPinned = 0
    /\ before.coldLastUse <= before.done
    /\ LET unquiescent == before.lastUse > before.done
                          \/ before.cpPins # 0
                          \/ before.coldPinned # 0
                          \/ before.coldLastUse > before.done
       IN after = [before EXCEPT
              !.migDir = 1,
              !.migSrc = before.cpPage,
              !.migDst = ColdHostPage,
              !.cpPins = @ + 1,
              !.coldAlive = 0,
              !.coldPinned = 0,
              !.coldLastUse = 0,
              !.badCommit = @ \/ unquiescent]

CommitDemote(before, after) ==
    /\ before.migDir = 1
    /\ LET quiescent == before.cpPins = 1 /\ before.lastUse <= before.done
           unquiescent == before.cpPins # 1 \/ before.lastUse > before.done
       IN after = IF quiescent THEN [before EXCEPT
              !.migDir = 0,
              !.migSrc = 0,
              !.migDst = 0,
              !.cpPins = @ - 1,
              !.cpPage = before.migDst,
              !.freeMask = Mask(Bits(before.freeMask) \cup {before.migSrc}),
              !.badCommit = @ \/ unquiescent]
          ELSE [before EXCEPT
              !.migDir = 0,
              !.migSrc = 0,
              !.migDst = 0,
              !.cpPins = @ - 1,
              !.freeMask = Mask(Bits(before.freeMask) \cup {before.migDst})]

BeginPromote(before, after) ==
    /\ before.migDir = 0
    /\ before.cpPins = 0
    /\ before.lastUse <= before.done
    /\ before.cpPage \in HostPages
    /\ UnaliasedDeviceFree(before) # {}
    /\ LET dst == MinOf(UnaliasedDeviceFree(before))
           unquiescent == before.lastUse > before.done \/ before.cpPins # 0
       IN after = [before EXCEPT
              !.migDir = 2,
              !.migSrc = before.cpPage,
              !.migDst = dst,
              !.cpPins = @ + 1,
              !.freeMask = Mask(Bits(before.freeMask) \ {dst}),
              !.badCommit = @ \/ unquiescent]

CommitPromote(before, after) ==
    /\ before.migDir = 2
    /\ LET quiescent == before.cpPins = 1 /\ before.lastUse <= before.done
           unquiescent == before.cpPins # 1 \/ before.lastUse > before.done
       IN after = IF quiescent THEN [before EXCEPT
              !.migDir = 0,
              !.migSrc = 0,
              !.migDst = 0,
              !.cpPins = @ - 1,
              !.cpPage = before.migDst,
              !.freeMask = Mask(Bits(before.freeMask) \cup {before.migSrc}),
              !.badCommit = @ \/ unquiescent]
          ELSE [before EXCEPT
              !.migDir = 0,
              !.migSrc = 0,
              !.migDst = 0,
              !.cpPins = @ - 1,
              !.freeMask = Mask(Bits(before.freeMask) \cup {before.migDst})]

AbortDrained(before, after) ==
    /\ before.migDir \in {1, 2}
    /\ after = [before EXCEPT
           !.migDir = 0,
           !.migSrc = 0,
           !.migDst = 0,
           !.cpPins = @ - 1,
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.migDst})]

AbortUnconfirmed(before, after) ==
    /\ before.migDir \in {1, 2}
    /\ after = [before EXCEPT
           !.migDir = 0,
           !.migSrc = 0,
           !.migDst = 0,
           !.cpPins = @ - 1,
           !.leakedMask = Mask(Bits(before.leakedMask) \cup {before.migDst})]

PinReader(before, after) ==
    /\ before.readerPin = 0
    /\ after = [before EXCEPT !.readerPin = 1, !.cpPins = @ + 1]

UseReader(before, after, fence) ==
    /\ before.readerPin = 1
    /\ fence \in (before.lastUse + 1)..2
    /\ after = [before EXCEPT !.lastUse = fence]

UnpinReader(before, after) ==
    /\ before.readerPin = 1
    /\ after = [before EXCEPT !.readerPin = 0, !.cpPins = @ - 1]

PinColdHost(before, after) ==
    /\ before.coldAlive = 1
    /\ before.coldPinned = 0
    /\ after = [before EXCEPT !.coldPinned = 1]

UseColdHost(before, after, fence) ==
    /\ before.coldAlive = 1
    /\ before.coldPinned = 1
    /\ fence \in (before.coldLastUse + 1)..2
    /\ after = [before EXCEPT !.coldLastUse = fence]

UnpinColdHost(before, after) ==
    /\ before.coldAlive = 1
    /\ before.coldPinned = 1
    /\ after = [before EXCEPT !.coldPinned = 0]

PinAnc(before, after) ==
    /\ before.ancAlive = 1
    /\ before.ancPinned = 0
    /\ after = [before EXCEPT !.ancPinned = 1]

UseAnc(before, after) ==
    /\ before.ancAlive = 1
    /\ before.ancPinned = 1
    /\ before.ancLastUse = 0
    /\ before.done = 0
    /\ after = [before EXCEPT !.ancLastUse = 1]

UnpinAnc(before, after) ==
    /\ before.ancAlive = 1
    /\ before.ancPinned = 1
    /\ after = [before EXCEPT !.ancPinned = 0]

Complete(before, after, fence) ==
    /\ fence \in (before.done + 1)..2
    /\ after = [before EXCEPT !.done = fence]

Step(before, after) ==
    \/ BeginDemote(before, after)
    \/ BeginDemoteCompactingHostSnapshot(before, after)
    \/ BeginDemoteEvictingColdHost(before, after)
    \/ CommitDemote(before, after)
    \/ BeginPromote(before, after)
    \/ CommitPromote(before, after)
    \/ AbortDrained(before, after)
    \/ AbortUnconfirmed(before, after)
    \/ PinReader(before, after)
    \/ (\E fence \in 1..2 : UseReader(before, after, fence))
    \/ UnpinReader(before, after)
    \/ PinColdHost(before, after)
    \/ (\E fence \in 1..2 : UseColdHost(before, after, fence))
    \/ UnpinColdHost(before, after)
    \/ PinAnc(before, after)
    \/ UseAnc(before, after)
    \/ UnpinAnc(before, after)
    \/ (\E fence \in 1..2 : Complete(before, after, fence))
Next == Step(state, state')

WellTyped(st) ==
    /\ st.done \in 0..2
    /\ st.lastUse \in 0..2
    /\ st.cpPage \in Pages
    /\ st.cpPins \in 0..2
    /\ st.readerPin \in 0..1
    /\ st.migDir \in 0..2
    /\ st.migSrc \in Pages
    /\ st.migDst \in Pages
    /\ st.freeMask \in 0..255
    /\ st.leakedMask \in 0..255
    /\ st.badCommit \in BOOLEAN
    /\ st.coldAlive \in 0..1
    /\ st.coldPinned \in 0..1
    /\ st.coldLastUse \in 0..2
    /\ (st.coldAlive = 0 => st.coldPinned = 0 /\ st.coldLastUse = 0)
    /\ st.ancAlive \in 0..1
    /\ st.ancPinned \in 0..1
    /\ st.ancLastUse \in 0..1
    /\ (st.ancAlive = 0 => st.ancPinned = 0 /\ st.ancLastUse = 0)

ReservedSet(st) == IF st.migDir # 0 THEN {st.migDst} ELSE {}
ColdSet(st) == IF st.coldAlive = 1 THEN {ColdHostPage} ELSE {}

PagePartitionAt(st) ==
    LET cp == {st.cpPage}
        cold == ColdSet(st)
        aliased == AliasedHostPages(st)
        chain == CompactChainPages
        free == Bits(st.freeMask)
        res == ReservedSet(st)
        leaked == Bits(st.leakedMask)
    IN /\ cp \cap cold = {}
       /\ cp \cap aliased = {}
       /\ cp \cap chain = {}
       /\ cp \cap free = {}
       /\ cp \cap res = {}
       /\ cp \cap leaked = {}
       /\ cold \cap aliased = {}
       /\ cold \cap chain = {}
       /\ cold \cap free = {}
       /\ cold \cap res = {}
       /\ cold \cap leaked = {}
       /\ aliased \cap chain = {}
       /\ aliased \cap free = {}
       /\ aliased \cap res = {}
       /\ aliased \cap leaked = {}
       /\ chain \cap free = {}
       /\ chain \cap res = {}
       /\ chain \cap leaked = {}
       /\ free \cap res = {}
       /\ free \cap leaked = {}
       /\ res \cap leaked = {}
       /\ (cp \cup cold \cup aliased \cup chain \cup free \cup res \cup leaked) = Pages

MigrationHoldsPinAndTierAt(st) ==
    /\ st.cpPins = st.readerPin + (IF st.migDir # 0 THEN 1 ELSE 0)
    /\ (st.migDir = 0 => st.migSrc = 0 /\ st.migDst = 0)
    /\ (st.migDir = 1 => st.migSrc = st.cpPage /\ st.migSrc \in DevicePages /\ st.migDst \in HostPages)
    /\ (st.migDir = 2 => st.migSrc = st.cpPage /\ st.migSrc \in HostPages /\ st.migDst \in DevicePages)

MigrationRequiresQuiescenceAt(st) ==
    ~st.badCommit

AliasedPageNeverMigratedAt(st) ==
    /\ st.cpPage \notin AliasedHostPages(st)
    /\ (st.migDir # 0 => st.migDst \notin AliasedHostPages(st))
    /\ AliasedHostPages(st) \cap Bits(st.leakedMask) = {}

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ PagePartitionAt(st)
    /\ MigrationHoldsPinAndTierAt(st)
    /\ MigrationRequiresQuiescenceAt(st)
    /\ AliasedPageNeverMigratedAt(st)

TypeOK == WellTyped(state)
PagePartition == PagePartitionAt(state)
MigrationHoldsPinAndTier == MigrationHoldsPinAndTierAt(state)
MigrationRequiresQuiescence == MigrationRequiresQuiescenceAt(state)
AliasedPageNeverMigrated == AliasedPageNeverMigratedAt(state)

Projection(st) == <<st.done, st.lastUse, st.cpPage, st.cpPins, st.readerPin,
                    st.migDir, st.migSrc, st.migDst, st.freeMask, st.leakedMask,
                    IF st.badCommit THEN 1 ELSE 0,
                    st.coldAlive, st.coldPinned, st.coldLastUse,
                    st.ancAlive, st.ancPinned, st.ancLastUse>>
Decode(v) == [done |-> v[1], lastUse |-> v[2], cpPage |-> v[3], cpPins |-> v[4],
              readerPin |-> v[5], migDir |-> v[6], migSrc |-> v[7], migDst |-> v[8],
              freeMask |-> v[9], leakedMask |-> v[10], badCommit |-> v[11] = 1,
              coldAlive |-> v[12], coldPinned |-> v[13], coldLastUse |-> v[14],
              ancAlive |-> v[15], ancPinned |-> v[16], ancLastUse |-> v[17]]
ObservedState(v) == Decode(v)

AllowedEdge(edge) ==
    LET before == Decode(edge[1])
        action == edge[2]
        after == Decode(edge[3])
    IN /\ Projection(before) = edge[1] /\ Projection(after) = edge[3]
       /\ ObservedSafe(before) /\ ObservedSafe(after)
       /\ CASE action[1] = 1 -> BeginDemote(before, after)
            [] action[1] = 2 -> CommitDemote(before, after)
            [] action[1] = 3 -> BeginPromote(before, after)
            [] action[1] = 4 -> CommitPromote(before, after)
            [] action[1] = 5 -> AbortDrained(before, after)
            [] action[1] = 6 -> AbortUnconfirmed(before, after)
            [] action[1] = 7 -> PinReader(before, after)
            [] action[1] = 8 -> UseReader(before, after, action[3])
            [] action[1] = 9 -> UnpinReader(before, after)
            [] action[1] = 10 -> Complete(before, after, action[3])
            [] action[1] = 11 -> after = before
            [] action[1] = 12 -> BeginDemoteEvictingColdHost(before, after)
            [] action[1] = 13 -> PinColdHost(before, after)
            [] action[1] = 14 -> UseColdHost(before, after, action[3])
            [] action[1] = 15 -> UnpinColdHost(before, after)
            [] action[1] = 16 -> BeginDemoteCompactingHostSnapshot(before, after)
            [] action[1] = 17 -> PinAnc(before, after)
            [] action[1] = 18 -> UseAnc(before, after)
            [] action[1] = 19 -> UnpinAnc(before, after)
            [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
