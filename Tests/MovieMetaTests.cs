using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

public class MovieMetaTests : IDisposable
{
    readonly string folder = Directory.CreateTempSubdirectory("movie-meta-").FullName;
    readonly Movie movie;

    public MovieMetaTests()
    {
        movie = new Movie(Path.Combine(folder, "movie.tif")) { OptionsCTF = new ProcessingOptionsMovieCTF(), OptionsMovement = new ProcessingOptionsMovieMovement() };
        movie.CTF.Defocus = 2.345M;
    }
    public void Dispose() => Directory.Delete(folder, true);

    byte[] Truncate()
    {
        byte[] whole = File.ReadAllBytes(movie.XMLPath);
        File.WriteAllBytes(movie.XMLPath, whole[..(whole.Length / 2)]);
        return whole;
    }

    [Fact]
    public void ASaveThatFailsPartwayLeavesThePreviousXmlInPlace()
    {
        movie.SaveMeta();
        byte[] saved = File.ReadAllBytes(movie.XMLPath);

        // A lone surrogate cannot be written, so this save fails near the end of the document.
        movie.CTF.Defocus = 1.5M;
        movie.PickingThresholds["\ud800"] = 1;
        Assert.ThrowsAny<ArgumentException>(() => movie.SaveMeta());

        Assert.Equal(saved, File.ReadAllBytes(movie.XMLPath));
        Assert.Equal(new[] { movie.XMLPath }, Directory.GetFiles(folder));
        Assert.Equal(2.345M, new Movie(movie.Path).CTF.Defocus);
    }

    [Fact]
    public async Task AReaderNeverSeesAnXmlBeingWritten()
    {
        movie.SaveMeta();
        using var stop = new CancellationTokenSource();
        var writer = Task.Run(() =>
        {
            // A save that throws must stop the reader too, or the test would never end.
            try { for (int i = 0; i < 300 && !stop.IsCancellationRequested; i++) movie.SaveMeta(); }
            finally { stop.Cancel(); }
        });
        int reads = 0;
        string failure = null;
        while (!stop.IsCancellationRequested && failure == null)
        {
            var read = new Movie(movie.Path);
            if (read.MetaLoadError != null || read.OptionsCTF == null || read.OptionsMovement == null || read.CTF.Defocus != 2.345M)
                failure = $"read {reads} found an incomplete XML";
            reads++;
        }
        stop.Cancel();
        await writer;
        Assert.Null(failure);
        Assert.True(reads > 0);
    }

    [Fact]
    public void AnUnreadableXmlLoadsAsAnEmptyMovieThatRefusesToBeAddedTo()
    {
        Assert.Null(Record.Exception(() => new Movie(movie.Path).ThrowIfMetaUnreadable()));   // no XML yet
        movie.SaveMeta();
        Assert.Null(new Movie(movie.Path).MetaLoadError);

        byte[] whole = Truncate();
        var truncated = new Movie(movie.Path);
        Assert.NotNull(truncated.MetaLoadError);
        Assert.Null(truncated.OptionsCTF);   // existing callers still get the defaults
        Assert.Equal(new CTF().Defocus, truncated.CTF.Defocus);
        Assert.Contains(movie.XMLPath, Assert.Throws<InvalidDataException>(truncated.ThrowIfMetaUnreadable).Message);

        // Reading again after the XML is repaired clears the error.
        File.WriteAllBytes(movie.XMLPath, whole);
        truncated.LoadMeta();
        Assert.Null(truncated.MetaLoadError);
        Assert.Equal(2.345M, truncated.CTF.Defocus);
    }

    [Fact]
    public void JunkSegmentationRefusesAnXmlItCannotRead()
    {
        movie.SaveMeta();
        Directory.CreateDirectory(Path.GetDirectoryName(movie.AveragePath));
        using (var average = new Image(new float[64 * 64], new int3(64, 64, 1)))
            average.WriteMRC(movie.AveragePath, 1, true);
        Truncate();
        byte[] truncated = File.ReadAllBytes(movie.XMLPath);

        // It fails before it needs the network, and leaves the XML for whoever can repair it.
        var error = Assert.Throws<InvalidDataException>(() => MovieJunk.Segment(movie.Path, 1, null));
        Assert.Contains("cannot be read", error.Message);
        Assert.Equal(truncated, File.ReadAllBytes(movie.XMLPath));
    }
}
