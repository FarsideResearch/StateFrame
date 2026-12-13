// One offline Linux guest, one request, one bounded response after verified stop.
import Foundation
import Virtualization

let parent = getppid()
let input = FileHandle.standardInput
let output = FileHandle.standardOutput
let maxRequest = 64 << 20
let maxReply = 2 << 20

enum TransportError: Error { case invalid }

// The guest never sees the ledger. Only this owner can attest to a stop if
// the Python host disappears between PREPARED and REAPED.
func record(_ state: String) throws {
    let args = CommandLine.arguments
    let row: [String: Any] = [
        "schema": "stateframe-mutation-launch/1", "launch": args[3],
        "call": args[4], "role": args[5], "state": state,
        "t": DispatchTime.now().uptimeNanoseconds
    ]
    var line = try JSONSerialization.data(withJSONObject: row)
    line.append(10)
    try ledger.write(contentsOf: line)
    try ledger.synchronize()
}

func readExactly(_ file: FileHandle, _ size: Int) throws -> Data {
    var bytes = Data()
    while bytes.count < size {
        guard let next = try file.read(upToCount: size - bytes.count), !next.isEmpty
        else { throw TransportError.invalid }
        bytes.append(next)
    }
    return bytes
}

func frame(_ file: FileHandle, limit: Int) throws -> Data {
    let head = try readExactly(file, 4)
    let count = head.reduce(0) { ($0 << 8) | Int($1) }
    guard count > 0 && count <= limit else { throw TransportError.invalid }
    return try head + readExactly(file, count)
}

final class Owner: NSObject, VZVirtioSocketListenerDelegate, VZVirtualMachineDelegate {
    let vm: VZVirtualMachine
    let listener = VZVirtioSocketListener()
    var connection: VZVirtioSocketConnection?
    var stopping = false
    var cancelled = false
    var expired = false

    init(_ directory: URL) throws {
        let loader = VZLinuxBootLoader(kernelURL: directory.appendingPathComponent("Image"))
        loader.initialRamdiskURL = directory.appendingPathComponent("initrd")
        loader.commandLine = "rdinit=/init quiet panic=-1 random.trust_cpu=on"
        let config = VZVirtualMachineConfiguration()
        config.cpuCount = 1
        config.memorySize = 768 << 20
        config.bootLoader = loader
        config.entropyDevices = [VZVirtioEntropyDeviceConfiguration()]
        config.socketDevices = [VZVirtioSocketDeviceConfiguration()]
        try config.validate()
        vm = VZVirtualMachine(configuration: config)
        super.init()
        vm.delegate = self
        listener.delegate = self
    }

    func start() {
        vm.start { result in
            guard case .success = result,
                  let socket = self.vm.socketDevices.first as? VZVirtioSocketDevice
            else { exit(70) }
            if self.cancelled || parent != getppid() {
                self.finish(nil)
                return
            }
            socket.setSocketListener(self.listener, forPort: 4050)
        }
    }

    func listener(_ listener: VZVirtioSocketListener,
                  shouldAcceptNewConnection connection: VZVirtioSocketConnection,
                  from socketDevice: VZVirtioSocketDevice) -> Bool {
        guard self.connection == nil && !stopping && !cancelled && parent == getppid() else { return false }
        let fd = connection.fileDescriptor
        let flags = fcntl(fd, F_GETFL)
        guard flags >= 0 && fcntl(fd, F_SETFL, flags & ~O_NONBLOCK) == 0 else { return false }
        self.connection = connection
        let file = FileHandle(fileDescriptor: connection.fileDescriptor, closeOnDealloc: false)
        DispatchQueue.global().async {
            do {
                let request = try frame(input, limit: maxRequest)
                try DispatchQueue.main.sync {
                    guard !self.cancelled && parent == getppid() else { throw TransportError.invalid }
                    try record("RELEASED")
                }
                try file.write(contentsOf: request)
                let response = try frame(file, limit: maxReply)
                DispatchQueue.main.async { self.finish(response) }
            } catch {
                DispatchQueue.main.async { self.finish(nil) }
            }
        }
        return true
    }

    // Never return guest bytes on timeout, early exit or uncertain teardown.
    func finish(_ response: Data?, timedOut: Bool = false) {
        guard !stopping else { return }
        // VZ cannot stop during part of startup. The start callback and
        // watchdog both retry, and no socket is accepted after cancellation.
        cancelled = true
        expired = expired || timedOut
        guard vm.canStop else { return }
        stopping = true
        vm.stop { error in
            guard error == nil && self.vm.state == .stopped else { exit(71) }
            do { try record("EXITED") } catch { exit(77) }
            if self.expired { exit(76) }
            guard let response = response, parent == getppid() else { exit(72) }
            do { try output.write(contentsOf: response) } catch { exit(73) }
            exit(0)
        }
    }

    func guestDidStop(_ virtualMachine: VZVirtualMachine) {
        if !stopping { exit(74) }
    }
    func virtualMachine(_ virtualMachine: VZVirtualMachine, didStopWithError error: Error) {
        exit(75)
    }
}

guard parent > 1, CommandLine.arguments.count == 8, VZVirtualMachine.isSupported,
      let fd = Int32(CommandLine.arguments[2]), fd > 2,
      Int32(CommandLine.arguments[6]) == parent,
      let budget = Int(CommandLine.arguments[7]), (1...150).contains(budget) else { exit(69) }
let ledger = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
signal(SIGPIPE, SIG_IGN)
let owner = try Owner(URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true))
let watchdog = DispatchSource.makeTimerSource(queue: .main)
let deadline = DispatchTime.now() + .seconds(budget)
watchdog.schedule(deadline: .now(), repeating: .milliseconds(100))
watchdog.setEventHandler {
    if DispatchTime.now() >= deadline + .seconds(3) { exit(71) }
    if getppid() != parent { owner.finish(nil) }
    else if DispatchTime.now() >= deadline { owner.finish(nil, timedOut: true) }
}
watchdog.resume()
try record("STARTED")
owner.start()
dispatchMain()
