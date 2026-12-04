using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using Warp;
using Warp.Headers;
using Warp.Tools;
using Warp.Workers;

namespace WarpWorker2;

static partial class WorkerProcess
{
    [MockCommand(WorkerCommandNames.LoadStack)]
    static void MockLoadStack(NamedSerializableObject command)
    {
        string path=(string)command.Content[0]; decimal scale=(decimal)command.Content[1];
        int3 raw=new(512,512,16);
        if(File.Exists(path) && new[]{".mrc",".mrcs",".map",".st"}.Contains(Path.GetExtension(path).ToLowerInvariant()))
            raw=MapHeader.ReadFromFile(path).Dimensions;
        if(scale<=0)throw new ArgumentOutOfRangeException(nameof(scale));
        MockStackDims=new(Math.Max(2,(int)Math.Round(raw.X*scale)/2*2),Math.Max(2,(int)Math.Round(raw.Y*scale)/2*2),Math.Max(1,raw.Z));
        OriginalStack?.Dispose();OriginalStack=null;OriginalStackOwner=Path.GetFileName(path);
        Console.WriteLine($"[MOCK] Synthetic stack geometry {MockStackDims}; source {path}");
    }

    [MockCommand(WorkerCommandNames.MovieProcessCTF)]
    static void MockMovieProcessCTF(NamedSerializableObject command)
    {
        string path=(string)command.Content[0];var options=(ProcessingOptionsMovieCTF)command.Content[1];
        uint seed=MockSeed(path);float sampling=MockSampling(options.BinnedPixelSizeMean);
        options.Dimensions=MockStackDims.MultXY(sampling);
        var movie=new Movie(path);movie.ThrowIfMetaUnreadable();movie.OptionsCTF=options;
        movie.CTF=new CTF {PixelSize=(decimal)sampling,Amplitude=options.Amplitude>0?options.Amplitude:.07m,
            Defocus=.7m+(seed%2300)/1000m,DefocusDelta=.03m+(seed%120)/1000m,DefocusAngle=seed%180,
            Cs=options.Cs>0?options.Cs:2.7m,Voltage=options.Voltage>0?options.Voltage:300,PhaseShift=options.DoPhase?.15m+(seed%30)/100m:0};
        // The real fit uses the requested grid (or the automatic one), limited by the patch grid the mock does not model.
        if(options.GridDims.Elements()==0)options.GridDims=Movie.AutoCtfGrid(new int2(MockStackDims),MockStackDims.Z,options.DosePerAngstromFrame,options.BinnedPixelSizeMean);
        int3 defocusDims=new(Math.Max(1,options.GridDims.X),Math.Max(1,options.GridDims.Y),1);
        movie.GridCTFDefocus=new CubicGrid(defocusDims,Enumerable.Range(0,(int)defocusDims.Elements()).Select(i=>(float)movie.CTF.Defocus+.004f*MockNoise(seed,i,0,3)).ToArray());
        movie.GridCTFPhase=new CubicGrid(new int3(1),[(float)movie.CTF.PhaseShift]);
        // An empty hole has no Thon rings, yet its fit to noise still reports a plausible resolution.
        bool noSignal=MockVariant(path,"nosignal");
        movie.CTFResolutionEstimate=MockVariant(path,"badctf")?8+(seed%20)/10m:noSignal?2.4m+(seed%40)/10m:2.5m+(seed%18)/10m;
        movie.CTFSignal=noSignal?(seed%36)/10.0:MockVariant(path,"badctf")?5.5+(seed%30)/10.0:8+(seed%250)/10.0;
        movie.CTFSpecimenThicknessAngstrom=options.FitThickness?(MockVariant(path,"thickice")?2500+seed%800:150+seed%700):0;
        movie.SimulatedBackground=MockSpectrumBackground;movie.SimulatedScale=MockSpectrumScale;
        float cutoff=sampling/(float)movie.CTFResolutionEstimate,rings=noSignal?0:1;
        movie.PS1D=MockPS1D(movie.CTF,cutoff,rings,seed,1);
        movie.CTFQuality=MockCTFQuality(cutoff);
        int window=options.Window>0?Math.Clamp(options.Window,64,512):256;
        float[] spectrum=MockSpectrum2D(movie.CTF,cutoff,rings,seed,window,0);
        MockWriteMrc(movie.PowerSpectrumPath,new(window,window/2,1),sampling,(x,y,_)=>spectrum[y*window+x]);
        MockPause(3000+(int)(seed%1000));movie.SaveMeta();
        Console.WriteLine($"[MOCK] Synthetic CTF, power spectrum and fit metadata for {path}");
    }

    // Measured spectra follow the CTF a mock fit reports, as "Fitted" follows them in a real fit; past the reported
    // resolution (cutoff, in cycles per pixel) the signal fades into noise, where real fits stop following the data.
    static Cubic1D MockSpectrumBackground=>new([new float2(0,.1f),new float2(.5f,.03f)]);
    static Cubic1D MockSpectrumScale=>new([new float2(0,1),new float2(.5f,.25f)]);
    static float MockFade(float frequency,float cutoff)=>1/(1+MathF.Exp(-(frequency-cutoff)*22));
    static float2[] MockPS1D(CTF ctf,float cutoff,float rings,uint seed,int noiseLayer)
    {
        float[] ctf1D=ctf.Get1D(128,true);var scale=MockSpectrumScale;
        return Enumerable.Range(0,128).Select(i=>{float f=i/256f;return new float2(f,rings*ctf1D[i]*ctf1D[i]*scale.Interp(f)*(1-.7f*MockFade(f,cutoff))+.03f*(1+3*MockFade(f,cutoff))*MockNoise(seed,i,0,noiseLayer));}).ToArray();
    }
    static float2[] MockCTFQuality(float cutoff)=>Enumerable.Range(0,128).Select(i=>{float f=i/256f;return new float2(f,Math.Clamp(.98f-.9f*MockFade(f,cutoff),0,1));}).ToArray();
    // Warp's layout: a window x window/2 half-plane with zero frequency at (window/2, window/2 - 1).
    static float[] MockSpectrum2D(CTF ctf,float cutoff,float rings,uint seed,int window,int noiseLayer)
    {
        var polar=new float2[window*window/2];
        for(int y=0;y<window/2;y++)for(int x=0;x<window;x++)
        {double xx=(x-window/2.0)/window,yy=(window/2-1-y)/(double)window;polar[y*window+x]=new float2((float)Math.Sqrt(xx*xx+yy*yy),(float)Math.Atan2(yy,xx));}
        float[] ctf2D=ctf.Get2D(polar,true);var background=MockSpectrumBackground;var scale=MockSpectrumScale;
        return Enumerable.Range(0,polar.Length).Select(i=>{float r=polar[i].X;return background.Interp(r)+rings*ctf2D[i]*ctf2D[i]*scale.Interp(r)*(1-.7f*MockFade(r,cutoff))+.08f*MockNoise(seed,i%window,i/window,noiseLayer);}).ToArray();
    }

    [MockCommand(WorkerCommandNames.MovieProcessMovement)]
    static void MockMovieProcessMovement(NamedSerializableObject command)
    {
        string path=(string)command.Content[0];var options=(ProcessingOptionsMovieMovement)command.Content[1];uint seed=MockSeed(path);
        options.Dimensions=MockStackDims.MultXY(MockSampling(options.BinnedPixelSizeMean));
        var movie=new Movie(path){OptionsMovement=options,MeanFrameMovement=MockVariant(path,"highmotion")?5+(seed%30)/10m:.3m+(seed%13)/10m};
        movie.GridMovementX=new CubicGrid(new int3(1),[0]);movie.GridMovementY=new CubicGrid(new int3(1),[0]);
        var track=Enumerable.Range(0,MockStackDims.Z).Select(i=>i/(float)Math.Max(1,MockStackDims.Z-1)).ToArray();
        MockDirectory(movie.MotionTracksPath);
        // The viewer expects a dictionary keyed by spatial grid cell.
        File.WriteAllText(movie.MotionTracksPath,JsonSerializer.Serialize(new System.Collections.Generic.Dictionary<string,object>{["0_0"]=new{x=track.Select(t=>t*(float)movie.MeanFrameMovement*3).ToArray(),y=track.Select(t=>MathF.Sin(t*3)*(float)movie.MeanFrameMovement).ToArray()}}));
        MockPause(100+(int)(seed%50));movie.SaveMeta();
        Console.WriteLine($"[MOCK] Synthetic motion for {path}");
    }

    const float MockAverageLevel=2;

    [MockCommand(WorkerCommandNames.MovieExportMovie)]
    static void MockMovieExportMovie(NamedSerializableObject command)
    {
        string path=(string)command.Content[0];var options=(ProcessingOptionsMovieExport)command.Content[1];
        if(options.DoStack)throw new NotSupportedException("Aligned movie-stack export is not implemented by the real exporter and cannot be simulated as successful.");
        var movie=new Movie(path);movie.ThrowIfMetaUnreadable();
        uint seed=MockSeed(path);float sampling=MockSampling(options.BinnedPixelSizeMean);options.Dimensions=MockStackDims.MultXY(sampling);
        int3 dims=new(MockStackDims.X,MockStackDims.Y,1);
        // Summed frames hold counts: the averages sit on a positive level, as the tilt-series intensity walk expects.
        if(options.DoAverage)MockWriteMrc(movie.AveragePath,dims,sampling,(x,y,z)=>MockAverageLevel+MockMicrograph(seed,x,y,dims.X,dims.Y));
        if(options.DoDenoise)
        {
            int frames=MockStackDims.Z-Math.Max(0,options.SkipFirstN)-Math.Max(0,options.SkipLastN);
            if(frames>=2){MockWriteMrc(movie.AverageOddPath,dims,sampling,(x,y,z)=>MockAverageLevel+MockMicrograph(seed,x,y,dims.X,dims.Y,.3f,1));MockWriteMrc(movie.AverageEvenPath,dims,sampling,(x,y,z)=>MockAverageLevel+MockMicrograph(seed,x,y,dims.X,dims.Y,.3f,2));}
            else{File.Delete(movie.AverageOddPath);File.Delete(movie.AverageEvenPath);File.Delete(movie.DenoiseTrainingOddPath);File.Delete(movie.DenoiseTrainingEvenPath);}
        }
        movie.OptionsMovieExport=options;MockPause();movie.SaveMeta();Console.WriteLine($"[MOCK] Synthetic average/halves for {path}");
    }

    [MockCommand(WorkerCommandNames.MovieCreateThumbnail)]
    static void MockMovieCreateThumbnail(NamedSerializableObject command)
    {
        string path=(string)command.Content[0];var movie=new Movie(path);int size=Math.Clamp((int)command.Content[1],16,1024);uint seed=MockSeed(path);
        MockWritePng(movie.ThumbnailsPath,size,size,(x,y)=>(byte)Math.Clamp(155+MockMicrograph(seed,x,y,size,size,.08f)*70,0,255));
        Console.WriteLine($"[MOCK] Synthetic thumbnail for {path}");
    }
    // The preview math is real; only the PNG writer is the mock's, so the file carries its provenance.
    [MockCommand(WorkerCommandNames.MicrographCreatePreview)]
    static void MockMicrographCreatePreview(NamedSerializableObject command)
    {
        string source=(string)command.Content[0],destination=(string)command.Content[1];int maxSize=(int)command.Content[2];
        var (gray,width,height)=MicrographPreview.RenderFile(source,maxSize,(string)command.Content[3]);
        MockWritePng(destination,width,height,(x,y)=>(byte)gray[(height-1-y)*width+x]);
        Console.WriteLine($"[MOCK] Preview for {source}");
    }
    [MockCommand(WorkerCommandNames.LoadBoxNet)] static void MockLoadBoxNet(NamedSerializableObject command)=>Console.WriteLine("[MOCK] BoxNet initialization ignored.");
    [MockCommand(WorkerCommandNames.DropBoxNet)] static void MockDropBoxNet(NamedSerializableObject command) { }
    [MockCommand(WorkerCommandNames.MoviePickBoxNet)] static void MockMoviePickBoxNet(NamedSerializableObject command)
    { var movie=new Movie((string)command.Content[0]);movie.ThrowIfMetaUnreadable();movie.SaveMeta();Console.WriteLine("[MOCK] Legacy BoxNet inference skipped; use blob picking for synthetic coordinates."); }
    [MockCommand(WorkerCommandNames.MovieExportParticles)]
    static void MockMovieExportParticles(NamedSerializableObject command)=>MockExtract((string)command.Content[0],(ProcessingOptionsParticleExport)command.Content[1],((float2[])command.Content[2]).Length);
    [MockCommand(WorkerCommandNames.MovieExportParticlesFromFile)]
    static void MockMovieExportParticlesFromFile(NamedSerializableObject command)=>MockExtract((string)command.Content[4],(ProcessingOptionsParticleExport)command.Content[5],((float2[])command.Content[6]).Length);
}
