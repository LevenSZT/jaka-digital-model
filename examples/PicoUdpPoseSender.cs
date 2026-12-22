using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Text;
using UnityEngine;
using UnityEngine.XR;

public class PicoUdpPoseSender : MonoBehaviour
{
    public string pcIp = "192.168.1.100";
    public int pcPort = 5005;
    public string deviceId = "pico-headset-01";
    public float sendRateHz = 60.0f;

    private UdpClient udp;
    private IPEndPoint endpoint;
    private InputDevice leftDevice;
    private InputDevice rightDevice;
    private int seq;
    private float nextSendTime;

    void Start()
    {
        udp = new UdpClient();
        endpoint = new IPEndPoint(IPAddress.Parse(pcIp), pcPort);
        RefreshDevices();
        SendHello();
    }

    void Update()
    {
        if (!leftDevice.isValid || !rightDevice.isValid)
        {
            RefreshDevices();
        }

        if (Time.realtimeSinceStartup < nextSendTime)
        {
            return;
        }

        nextSendTime = Time.realtimeSinceStartup + 1.0f / Mathf.Max(1.0f, sendRateHz);
        SendPose();
    }

    void RefreshDevices()
    {
        leftDevice = InputDevices.GetDeviceAtXRNode(XRNode.LeftHand);
        rightDevice = InputDevices.GetDeviceAtXRNode(XRNode.RightHand);
    }

    void SendHello()
    {
        string json = "{"
            + JsonPair("type", "hello") + ","
            + JsonPair("device_id", deviceId) + ","
            + JsonPair("timestamp", Time.realtimeSinceStartup) + ","
            + JsonPair("seq", seq++)
            + "}";
        Send(json);
    }

    void SendPose()
    {
        string json = "{"
            + JsonPair("type", "pose") + ","
            + JsonPair("device_id", deviceId) + ","
            + JsonPair("timestamp", Time.realtimeSinceStartup) + ","
            + JsonPair("seq", seq++) + ","
            + "\"left\":" + DeviceToJson(leftDevice) + ","
            + "\"right\":" + DeviceToJson(rightDevice)
            + "}";
        Send(json);
    }

    string DeviceToJson(InputDevice device)
    {
        Vector3 pos = Vector3.zero;
        Quaternion rot = Quaternion.identity;
        float trigger = 0.0f;
        float grip = 0.0f;
        bool primary = false;
        bool secondary = false;
        bool menu = false;
        Vector2 joystick = Vector2.zero;

        bool hasPos = device.TryGetFeatureValue(CommonUsages.devicePosition, out pos);
        bool hasRot = device.TryGetFeatureValue(CommonUsages.deviceRotation, out rot);
        device.TryGetFeatureValue(CommonUsages.trigger, out trigger);
        device.TryGetFeatureValue(CommonUsages.grip, out grip);
        device.TryGetFeatureValue(CommonUsages.primaryButton, out primary);
        device.TryGetFeatureValue(CommonUsages.secondaryButton, out secondary);
        device.TryGetFeatureValue(CommonUsages.menuButton, out menu);
        device.TryGetFeatureValue(CommonUsages.primary2DAxis, out joystick);

        bool valid = device.isValid && hasPos && hasRot;

        return "{"
            + JsonPair("valid", valid) + ","
            + JsonArray("position", pos.x, pos.y, pos.z) + ","
            + JsonArray("rotation", rot.x, rot.y, rot.z, rot.w) + ","
            + JsonPair("trigger", trigger) + ","
            + JsonPair("grip", grip) + ","
            + JsonPair("primary_button", primary) + ","
            + JsonPair("secondary_button", secondary) + ","
            + JsonPair("menu_button", menu) + ","
            + JsonArray("joystick", joystick.x, joystick.y)
            + "}";
    }

    void Send(string json)
    {
        byte[] data = Encoding.UTF8.GetBytes(json);
        udp.Send(data, data.Length, endpoint);
    }

    static string JsonPair(string key, string value)
    {
        return "\"" + key + "\":\"" + value + "\"";
    }

    static string JsonPair(string key, float value)
    {
        return "\"" + key + "\":" + value.ToString("R", CultureInfo.InvariantCulture);
    }

    static string JsonPair(string key, int value)
    {
        return "\"" + key + "\":" + value.ToString(CultureInfo.InvariantCulture);
    }

    static string JsonPair(string key, bool value)
    {
        return "\"" + key + "\":" + (value ? "true" : "false");
    }

    static string JsonArray(string key, params float[] values)
    {
        StringBuilder builder = new StringBuilder();
        builder.Append("\"").Append(key).Append("\":[");
        for (int i = 0; i < values.Length; i++)
        {
            if (i > 0)
            {
                builder.Append(",");
            }
            builder.Append(values[i].ToString("R", CultureInfo.InvariantCulture));
        }
        builder.Append("]");
        return builder.ToString();
    }

    void OnApplicationQuit()
    {
        udp?.Close();
    }
}
