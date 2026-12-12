// Commit decompiler parameters and return types, then export the program XML.
//
// Usage:
//   -postScript ExportGhidraPrototypes.java <output.xml>

import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.pcode.HighFunctionDBUtil;
import ghidra.program.model.pcode.HighFunctionDBUtil.ReturnCommitOption;
import ghidra.program.model.symbol.SourceType;
import ghidra.util.exception.DuplicateNameException;
import ghidra.util.exception.InvalidInputException;
import java.io.IOException;

public class ExportGhidraPrototypes extends GhidraScript {
    @Override
    public void run() throws Exception {
        String[] args = getScriptArgs();
        if (args.length != 1) {
            throw new IllegalArgumentException("usage: ExportGhidraPrototypes.java <output.xml>");
        }
        commitPrototypes();
        runScript("ExportGhidraXml.java", args);
    }

    private void commitPrototypes() throws Exception {
        DecompInterface decompiler = new DecompInterface();
        int committed = 0;
        int preserved = 0;
        int thunks = 0;
        int failed = 0;
        try {
            decompiler.toggleCCode(false);
            if (!decompiler.openProgram(currentProgram)) {
                throw new IOException("Could not start the decompiler: " + decompiler.getLastMessage());
            }

            monitor.setMessage("Committing decompiler prototypes");
            monitor.initialize(currentProgram.getFunctionManager().getFunctionCount());
            for (Function function : currentProgram.getFunctionManager().getFunctions(true)) {
                monitor.checkCancelled();
                monitor.incrementProgress(1);
                if (function.isThunk()) {
                    // A thunk shares its signature with the destination.
                    thunks++;
                    continue;
                }
                SourceType source = function.getSignatureSource();
                if (source == SourceType.IMPORTED || source == SourceType.USER_DEFINED) {
                    preserved++;
                    continue;
                }
                DecompileResults result = decompiler.decompileFunction(function, 30, monitor);
                monitor.checkCancelled();
                if (!result.decompileCompleted() || result.getHighFunction() == null) {
                    failed++;
                    println("Could not decompile " + function.getName() + " at "
                        + function.getEntryPoint() + ": " + result.getErrorMessage());
                    continue;
                }
                try {
                    HighFunctionDBUtil.commitParamsToDatabase(result.getHighFunction(), true,
                        ReturnCommitOption.COMMIT, SourceType.ANALYSIS);
                    committed++;
                }
                catch (DuplicateNameException | InvalidInputException error) {
                    failed++;
                    println("Could not commit " + function.getName() + " at "
                        + function.getEntryPoint() + ": " + error.getMessage());
                }
            }
        }
        finally {
            decompiler.dispose();
        }
        println(String.format("Prototypes committed: %d; existing signatures preserved: %d; "
            + "thunks skipped: %d; failures: %d", committed, preserved, thunks, failed));
    }
}
