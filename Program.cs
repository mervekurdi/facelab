using OpenCvSharp;
using OpenCvSharp.Face;
using System.IO;

class Program
{
    static readonly string ProjectRoot =
    Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", ".."));
    static string CascadePath = Path.Combine(ProjectRoot, "assets", "haarcascade_frontalface_default.xml");
    static string DataDir = Path.Combine(ProjectRoot, "data");
    static string ModelPath = Path.Combine(ProjectRoot, "model.yml");


    static void Main(string[] args)
    {
        // If launched without arguments (like from Visual Studio), open camera directly.
        if (args.Length == 0)
        {
            RunAuto(); // tries recognition; falls back to detect-only if no model
            return;
        }

        var mode = args[0].ToLowerInvariant();

        if (mode == "collect")
        {
            if (args.Length < 2)
            {
                Console.WriteLine("label required: collect <label>");
                return;
            }
            Collect(args[1]);
        }
        else if (mode == "train")
        {
            Train();
        }
        else if (mode == "run")
        {
            RunAuto(); // same behavior for 'run' (recognize if model exists)
        }
        else
        {
            Console.WriteLine("Unknown command.");
        }
    }



    static void Collect(string label)
    {
        Directory.CreateDirectory(DataDir);
        var labelDir = Path.Combine(DataDir, label);
        Directory.CreateDirectory(labelDir);

        using var cascade = new CascadeClassifier(CascadePath);
        using var cap = new VideoCapture(0);
        if (!cap.IsOpened()) { Console.WriteLine("Camera could not be opened."); return; }

        Console.WriteLine("Collecting... Press 'q' to quit. Try neutral/smile and small head turns.");
        int saved = 0;

        using var window = new Window("Collect");
        using var frame = new Mat();

        while (true)
        {
            cap.Read(frame);
            if (frame.Empty()) continue;

            using var gray = new Mat();
            Cv2.CvtColor(frame, gray, ColorConversionCodes.BGR2GRAY);
            Cv2.EqualizeHist(gray, gray);

            var faces = cascade.DetectMultiScale(gray, 1.2, 5, HaarDetectionTypes.ScaleImage, new Size(80, 80));
            foreach (var rect in faces)
            {
                Cv2.Rectangle(frame, rect, Scalar.LightGreen, 2);
                using var faceROI = new Mat(gray, rect);
                using var resized = new Mat();
                Cv2.Resize(faceROI, resized, new Size(200, 200));

                // Save every ~3rd detection until ~120 samples
                if (saved < 120 && (saved % 3 == 0))
                {
                    string path = Path.Combine(labelDir, $"{DateTime.Now.Ticks}.png");
                    Cv2.ImWrite(path, resized);
                }
                saved++;
            }

            window.ShowImage(frame);
            var key = Cv2.WaitKey(10);
            if ((char)key == 'q') break;
            if (saved >= 360) break; // hard stop
        }

        Console.WriteLine($"Collection done. Saved to: {labelDir}");
    }

    static void Train()
    {
        var images = new List<Mat>();
        var labels = new List<int>();
        var labelMap = new Dictionary<int, string>();
        int labelIndex = 0;

        if (!Directory.Exists(DataDir))
        {
            Console.WriteLine("data/ not found. Run 'collect' first.");
            return;
        }

        foreach (var personDir in Directory.GetDirectories(DataDir))
        {
            string name = Path.GetFileName(personDir);
            labelMap[labelIndex] = name;

            foreach (var imgPath in Directory.GetFiles(personDir, "*.png"))
            {
                using var img = Cv2.ImRead(imgPath, ImreadModes.Grayscale);
                if (img.Empty()) continue;

                using var resized = new Mat();
                Cv2.Resize(img, resized, new Size(200, 200));
                images.Add(resized.Clone()); // keep a copy
                labels.Add(labelIndex);
            }
            labelIndex++;
        }

        if (images.Count == 0)
        {
            Console.WriteLine("No training images found.");
            return;
        }

        var recognizer = LBPHFaceRecognizer.Create(radius: 1, neighbors: 8, gridX: 8, gridY: 8, threshold: 100.0);
        recognizer.Train(images, labels);

        File.WriteAllLines(ModelPath + ".labels", labelMap.Select(kv => $"{kv.Key}:{kv.Value}"));
        recognizer.Write(ModelPath);

        Console.WriteLine($"Model saved: {ModelPath}");
    }

    static void RunAuto()
    {
        // Try to load model and labels; if not present, we’ll do detect-only.
        Dictionary<int, string> idToName = new();
        OpenCvSharp.Face.FaceRecognizer? recognizer = null;

        if (File.Exists(ModelPath))
        {
            recognizer = OpenCvSharp.Face.LBPHFaceRecognizer.Create();
            recognizer.Read(ModelPath);

            var labelsFile = ModelPath + ".labels";
            if (File.Exists(labelsFile))
            {
                foreach (var line in File.ReadAllLines(labelsFile))
                {
                    var parts = line.Split(':');
                    if (parts.Length == 2 && int.TryParse(parts[0], out int id))
                        idToName[id] = parts[1];
                }
            }
            Console.WriteLine("Model loaded. Running recognition...");
        }
        else
        {
            Console.WriteLine("No model found — running DETECT-ONLY. (Collect + Train to enable names)");
        }

        using var cascade = new OpenCvSharp.CascadeClassifier(CascadePath);
        using var cap = new OpenCvSharp.VideoCapture(0);
        if (!cap.IsOpened()) { Console.WriteLine("Camera could not be opened."); return; }

        using var window = new OpenCvSharp.Window("Camera");
        using var frame = new OpenCvSharp.Mat();

        while (true)
        {
            cap.Read(frame);
            if (frame.Empty()) continue;

            using var gray = new OpenCvSharp.Mat();
            OpenCvSharp.Cv2.CvtColor(frame, gray, OpenCvSharp.ColorConversionCodes.BGR2GRAY);
            OpenCvSharp.Cv2.EqualizeHist(gray, gray);

            var faces = cascade.DetectMultiScale(gray, 1.2, 5,
                OpenCvSharp.HaarDetectionTypes.ScaleImage, new OpenCvSharp.Size(80, 80));

            foreach (var rect in faces)
            {
                OpenCvSharp.Cv2.Rectangle(frame, rect, OpenCvSharp.Scalar.Yellow, 2);

                if (recognizer != null)
                {
                    using var faceROI = new OpenCvSharp.Mat(gray, rect);
                    using var resized = new OpenCvSharp.Mat();
                    OpenCvSharp.Cv2.Resize(faceROI, resized, new OpenCvSharp.Size(200, 200));

                    recognizer.Predict(resized, out int label, out double confidence);
                    var name = idToName.ContainsKey(label) ? idToName[label] : $"ID {label}";
                    string text = (confidence < 90.0) ? $"{name} ({confidence:F1})" : "Unknown";

                    OpenCvSharp.Cv2.PutText(frame, text,
                        new OpenCvSharp.Point(rect.X, rect.Y - 10),
                        OpenCvSharp.HersheyFonts.HersheySimplex, 0.7,
                        OpenCvSharp.Scalar.Yellow, 2);
                }
            }

            window.ShowImage(frame);
            var key = OpenCvSharp.Cv2.WaitKey(10);
            if ((char)key == 'q') break; // press 'q' to quit
        }
    }

}
