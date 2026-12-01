args = If[$ScriptCommandLine === {},
  Drop[$CommandLine, First[FirstPosition[$CommandLine, "-script"]] + 1],
  Rest[$ScriptCommandLine]];
If[!MemberQ[{1, 2, 5, 6}, Length[args]], Print["Expected: output.json [paclet-directory [q x0 x1 [model]]]"]; Exit[2]];
If[FileExistsQ[First[args]], Print["Output already exists"]; Exit[2]];
If[Length[args] >= 2, PacletDirectoryLoad[ExpandFileName[args[[2]]]]];
If[Needs["WaSABI`"] === $Failed, Exit[1]];

{q, x0, x1} = If[Length[args] >= 5, ImportString[#, "RawJSON"] & /@ args[[3 ;; 5]], {10, 1/20, 1/7}];
If[!TrueQ[q >= 1 && 1/30 < x0 < x1 < 1/6], Exit[2]];
models = {"1PAT1", "0PASchwarz"};
If[Length[args] == 6,
  If[!MemberQ[models, Last[args]], Exit[2]];
  models = {Last[args]}];
sample[name_] := Module[
  {b, wave, traj, omega, duration, end, r, times, om, phi, pairs, modes, h, check, indices, s},
  b = WaSABI`BinaryInspiral`BinaryInspiral[
    <|"M" -> 1, "r0" -> 1/x0, "\[Nu]" -> q/(1 + q)^2, "\[Phi]" -> 0|>,
    "Model" -> name];
  If[b === $Failed, Exit[1]];
  wave = b["Waveform"];
  traj = b["Trajectory"];
  omega[v_?NumericQ] := traj["\[CapitalOmega]"][v];
  duration = b["Duration"];
  If[!TrueQ[omega[0.] < N[x1^(3/2)] < omega[duration]], Exit[1]];
  end = s /. FindRoot[omega[s] == N[x1^(3/2)], {s, 0., duration}, Method -> "Brent"];
  r = 1./Subdivide[N[x0], N[x1], 2048];
  times = end (First[r]^4 - r^4)/(First[r]^4 - Last[r]^4);
  om = traj["\[CapitalOmega]"][times];
  phi = traj["\[Phi]"][times];
  pairs = Sort[wave["Modes"]];
  If[pairs =!= Flatten[Table[{l, m}, {l, 2, 5}, {m, l}], 1], Exit[1]];
  indices = {1, 1025, 2049};
  modes = Table[
    h = wave[p[[1]], p[[2]]][times];
    check = wave[p[[1]], -p[[2]]][times[[indices]]];
    If[!VectorQ[h, NumericQ] || Length[h] != Length[times] ||
       !TrueQ[Max[Abs[check - (-1)^p[[1]] Conjugate[h[[indices]]]]] < 10^-12], Exit[1]];
    <|"l" -> First[p], "m" -> Last[p], "re" -> Re[h], "im" -> Im[h]|>,
    {p, pairs}];
  <|"t" -> times, "omega" -> om, "phi" -> phi, "modes" -> modes|>
];

data = AssociationMap[sample, models];
If[Export[First[args], <|"q" -> q, "models" -> data|>, "RawJSON", "Compact" -> True] === $Failed, Exit[1]];
Exit[0];
