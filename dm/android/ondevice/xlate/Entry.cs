// The exported entry of the translator's library form (build_xlate.sh lib: libdmsh_xlate.so for the phone, libdmsh_xlate.dylib on the Mac for tests).
// The packing app calls ocn_xlate_main(argc, argv, out, err) in its own process instead of starting dmsh_xlate: an app may not start programs from its data folder.
//   - argv: the program's arguments without its name (<job file> <output folder>, or --source-sha).
//   - out, err: files for what the program prints on standard output and standard error (its [RED] lines); NULL: nowhere.
// Several threads may call at once (dm/android/tools/xlate_lib.py): each call's lines go to its own files. Returns Main's exit code; an exception that escapes
// Main returns 70.
using System;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;

static unsafe class OcnXlateEntry
{
    sealed class Routed : TextWriter   // Console.Out or Console.Error for every thread: the file of the call that thread is in
    {
        [ThreadStatic] public static TextWriter Out, Err;
        readonly bool _err;
        public Routed(bool err) { _err = err; }
        TextWriter Cur => _err ? Err : Out;
        public override Encoding Encoding => Encoding.UTF8;
        public override void Write(char c) => Cur?.Write(c);
        public override void Write(string s) => Cur?.Write(s);
        public override void Write(char[] b, int i, int n) => Cur?.Write(b, i, n);
        public override void WriteLine() => Cur?.WriteLine();
        public override void WriteLine(string s) => Cur?.WriteLine(s);
        public override void Flush() => Cur?.Flush();
    }

    // Program.cs's Main is private: found once by name (a constant, which NativeAOT keeps)
    static readonly Func<string[], int> Main = typeof(SwshXlate).GetMethod("Main", BindingFlags.Static | BindingFlags.NonPublic).CreateDelegate<Func<string[], int>>();
    static readonly object Lock = new();
    static bool _routed;

    static TextWriter Open(byte* path) => path == null ? null : new StreamWriter(Marshal.PtrToStringUTF8((IntPtr)path), false, new UTF8Encoding(false));

    [UnmanagedCallersOnly(EntryPoint = "ocn_xlate_main")]
    static int Run(int argc, byte** argv, byte* outPath, byte* errPath)
    {
        lock (Lock) if (!_routed) { Console.SetOut(new Routed(false)); Console.SetError(new Routed(true)); _routed = true; }
        var args = new string[argc];
        for (int i = 0; i < argc; i++) args[i] = Marshal.PtrToStringUTF8((IntPtr)argv[i]);
        try
        {
            Routed.Out = Open(outPath); Routed.Err = Open(errPath);
            return Main(args);
        }
        catch (Exception e) { Routed.Err?.WriteLine("[RED] dmsh_xlate: " + e.GetType().Name + ": " + e.Message); return 70; }
        finally { Routed.Out?.Dispose(); Routed.Err?.Dispose(); Routed.Out = Routed.Err = null; }
    }
}
