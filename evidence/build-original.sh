#!/bin/bash
# Compiles CDC's original files, unmodified, plus three small programs: Harness.cs for 2x2 tables, Load.cs for timings and Probe.cs for everything else.
# Needs Windows, the Visual Studio 2022 Build Tools, and Epi Info's source unzipped into a folder called original beside this repository.
# Then: bin/Probe.exe < inputs.txt, and bin/Harness.exe < ../conformance/twobytwo-inputs.csv
cd "$(dirname "$0")"; mkdir -p bin; export MSYS2_ARG_CONV_EXCL='*'
SRC=$(ls -d ../../original/*/); SRC=$(cygpath -m "${SRC%/}")
R="/c/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/MSBuild/Current/Bin/Roslyn"
G=$(cygpath -m /c/Windows/Microsoft.NET/assembly/GAC_MSIL)
C=$(ls $G/Microsoft.VisualBasic.Compatibility/*/*.dll); D=$(ls $G/System.Device/*/*.dll | head -1)
set -e
"$R/csc.exe" -nologo -nowarn:0168,0219,0649 -target:library -r:"$D" -out:bin/EpiInfo.Plugin.dll $(ls $SRC/EpiInfoPlugin/*.cs)
# Everything in this project except SingleMxN.cs, which needs R and is not used by the 2x2 table.
CS=$(ls $SRC/Epi.Statistics/*.cs | grep -v SingleMxN)
"$R/csc.exe" -nologo -nowarn:0168,0219 -target:library -r:bin/EpiInfo.Plugin.dll -out:bin/Epi.Statistics.dll $CS
# Label text only
"$R/csc.exe" -nologo -target:library -out:bin/Epi.Strings.dll $SRC/Epi.Core/SharedStrings.Designer.cs
A=$(cygpath -m /c/Windows/assembly/GAC/ADODB/*/adodb.dll); VC=$(ls $G/Microsoft.VisualBasic.Compatibility.Data/*/*.dll)
VB=$(grep -oE 'Compile Include="[^"]+' $SRC/StatisticsRepository/StatisticsRepository.vbproj | cut -d'"' -f2 | grep -v 'My Project' | sed "s#^#$SRC/StatisticsRepository/#")
"$R/vbc.exe" -nologo -nowarn -target:library -rootnamespace:StatisticsRepository -optionstrict- -optionexplicit+ -optioncompare:binary -optioninfer+ -imports:ADODB,Microsoft.VisualBasic,Microsoft.VisualBasic.Compatibility,Microsoft.VisualBasic.Compatibility.VB6,System,System.Collections,System.Collections.Generic,System.Data,System.Diagnostics,System.Linq,System.Xml.Linq -out:bin/StatisticsRepository.dll -r:bin/EpiInfo.Plugin.dll,bin/Epi.Statistics.dll,bin/Epi.Strings.dll,$C,$VC,$A,System.dll,System.Core.dll,System.Data.dll,System.Data.DataSetExtensions.dll,System.Xml.dll,System.Xml.Linq.dll $VB
"$R/csc.exe" -nologo -platform:x86 -out:bin/Harness.exe -r:bin/StatisticsRepository.dll,bin/EpiInfo.Plugin.dll Harness.cs
"$R/csc.exe" -nologo -platform:x86 -out:bin/Probe.exe -r:bin/StatisticsRepository.dll,bin/Epi.Statistics.dll,bin/EpiInfo.Plugin.dll Probe.cs
"$R/csc.exe" -nologo -platform:x86 -out:bin/Load.exe -r:bin/StatisticsRepository.dll,bin/Epi.Statistics.dll,bin/EpiInfo.Plugin.dll Load.cs
