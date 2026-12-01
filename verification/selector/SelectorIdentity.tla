------------------------- MODULE SelectorIdentity -------------------------
EXTENDS Naturals

CONSTANT PhysicalFirst
VARIABLES fixture, identity, left, right, output

Identities == {"complex", "chain", "segment"}
Operators == {"union", "intersection", "difference", "complement", "xor"}

\* Site labels identify physical occurrences. Polymer rows specify complex,
\* design chain, chain position, Segment ID, and inclusive Segment start.
Polymer ==
    [site \in {"AB.A1", "AB.A2", "AC.A1", "AC.A2", "AB.B1", "AB.B2", "AC.C1", "AC.C2"} |->
        CASE site = "AB.A1" -> <<"AB", "A", 1, "APrefix", 1>>
          [] site = "AB.A2" -> <<"AB", "A", 2, "Shared", 2>>
          [] site = "AC.A1" -> <<"AC", "A", 1, "APrefix", 1>>
          [] site = "AC.A2" -> <<"AC", "A", 2, "Shared", 2>>
          [] site = "AB.B1" -> <<"AB", "B", 1, "Shared", 1>>
          [] site = "AB.B2" -> <<"AB", "B", 2, "BSuffix", 2>>
          [] site = "AC.C1" -> <<"AC", "C", 1, "CPrefix", 1>>
          [] OTHER         -> <<"AC", "C", 2, "CSuffix", 2>>]

\* Ligand rows specify complex, design ligand, and optional canonical atom ID.
\* O1 and OX differ locally; C1 has identical local labels in both complexes.
Ligand ==
    [site \in {"AB.L.O1", "AC.L.OX", "AB.L.C1", "AC.L.C1", "AC.M.OX"} |->
        CASE site = "AB.L.O1" -> <<"AB", "L", "reference-O">>
          [] site = "AC.L.OX" -> <<"AC", "L", "reference-O">>
          [] site = "AB.L.C1" -> <<"AB", "L", "">>
          [] site = "AC.L.C1" -> <<"AC", "L", "">>
          [] OTHER           -> <<"AC", "M", "reference-O">>]

Universe(f) == IF f = "polymer" THEN DOMAIN Polymer ELSE DOMAIN Ligand
Owner(f, site) == IF f = "polymer" THEN Polymer[site][1] ELSE Ligand[site][1]

Key(f, id, site) ==
    CASE id = "complex" -> <<"local", site>>
      [] f = "ligand" ->
            LET atom == Ligand[site]
            IN IF atom[3] = "" THEN <<"local", site>>
               ELSE <<"atom", atom[2], atom[3]>>
      [] OTHER ->
            LET residue == Polymer[site]
            IN IF id = "chain" THEN <<"chain", residue[2], residue[3]>>
               ELSE <<"segment", residue[4], residue[3] - residue[5] + 1>>

Project(f, id, sites) == {Key(f, id, site) : site \in sites \cap Universe(f)}
ExpandFrom(f, id, sites, keys) ==
    {site \in sites \cap Universe(f) : Key(f, id, site) \in keys}

Apply(op, all, x, y) ==
    CASE op = "union"        -> x \cup y
      [] op = "intersection" -> x \cap y
      [] op = "difference"   -> x \ y
      [] op = "complement"   -> all \ x
      [] op = "xor"          -> (x \ y) \cup (y \ x)

Evaluate(f, id, x, y) ==
    LET all == Universe(f)
        a == Project(f, id, x)
        b == Project(f, id, y)
        quotient == Project(f, id, all)
    IN [op \in Operators |->
        LET keys == IF PhysicalFirst
                    THEN Project(f, id, Apply(op, all, x \cap all, y \cap all))
                    ELSE Apply(op, quotient, a, b)
        IN ExpandFrom(f, id, all, keys)]

\* Independent contract: enumerate the non-singleton classes of each fixture.
\* A and C both spell AC but have distinct Segment declarations. AB.B1 uses the
\* same Segment offset as AB.A2/AC.A2, not the same chain position.
Classes(f, id) ==
    LET shared ==
          CASE id = "complex" -> {}
            [] f = "ligand"   -> {{"AB.L.O1", "AC.L.OX"}}
            [] id = "chain"   -> {{"AB.A1", "AC.A1"}, {"AB.A2", "AC.A2"}}
            [] OTHER          -> {{"AB.A1", "AC.A1"}, {"AB.A2", "AC.A2", "AB.B1"}}
    IN shared \cup {{site} : site \in Universe(f) \ (UNION shared)}

ClassLogic(op, x, y) ==
    CASE op = "union"        -> x \/ y
      [] op = "intersection" -> x /\ y
      [] op = "difference"   -> x /\ ~y
      [] op = "complement"   -> ~x
      [] op = "xor"          -> x # y

Outside == "not-in-context"

Init ==
    /\ IF PhysicalFirst
          THEN /\ fixture = "polymer"
               /\ identity = "chain"
               /\ left = {"AB.A2"}
               /\ right = {"AC.A2"}
          ELSE /\ fixture \in {"polymer", "ligand"}
               /\ identity \in Identities
               /\ left \in SUBSET Universe(fixture)
               /\ right \in SUBSET Universe(fixture)
    \* The provider filter is exercised by giving both leaves a foreign site
    \* in the positive enumeration; it is not a member of either universe.
    /\ output = Evaluate(fixture, identity, left \cup {Outside}, right \cup {Outside})

\* Each state is a complete independent request; there is no temporal protocol.
Next == UNCHANGED <<fixture, identity, left, right, output>>

OnlyUniverse ==
    \A op \in Operators : output[op] \subseteq Universe(fixture)

Saturated ==
    \A op \in Operators, class \in Classes(fixture, identity) :
        class \cap output[op] = {} \/ class \subseteq output[op]

MatchesClassLogic ==
    \A op \in Operators, class \in Classes(fixture, identity) :
        LET picked == ClassLogic(op, class \cap left # {}, class \cap right # {})
        IN \A site \in class : (site \in output[op]) = picked

ComplexIndependent ==
    identity = "complex" =>
        \A op \in Operators, name \in {"AB", "AC"} :
            LET local == {site \in Universe(fixture) : Owner(fixture, site) = name}
            IN output[op] \cap local = Apply(op, local, left \cap local, right \cap local)

\* Each traversal can be implemented by accumulating singleton contributions.
\* Check the empty accumulator and insertion of any next occurrence into any
\* visited subset. Induction covers every traversal, without enumerating n!.
TraversalIndependent ==
    LET keys == Project(fixture, identity, right)
        projected(sites) == Project(fixture, identity, sites)
        expanded(sites) == ExpandFrom(fixture, identity, sites, keys)
    IN /\ projected({}) = {} /\ expanded({}) = {}
       /\ \A visited \in {left, left \cup {Outside}}, site \in Universe(fixture) \cup {Outside} :
           /\ projected(visited \cup {site}) = projected(visited) \cup projected({site})
           /\ expanded(visited \cup {site}) = expanded(visited) \cup expanded({site})
=============================================================================
