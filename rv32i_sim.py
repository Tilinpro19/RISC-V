#!/usr/bin/env python3
# =============================================================================
#  rv32i_sim.py  -  Simulador interactivo del ISA base RISC-V de 32 bits (RV32I)
# -----------------------------------------------------------------------------
#  Uso:   python3 rv32i_sim.py <archivo.bin>
#
#  El simulador mantiene:
#    - PC          : inicializado en 0x00000000.
#    - registros   : lista de 32 enteros de 32 bits (x0 hardwired a 0).
#    - memoria     : diccionario disperso  direccion(int) -> byte(int 0..255),
#                    con acceso Little-Endian.
#
#  CLI interactivo: step, pc, regs, mem, exit.
# =============================================================================

import sys

# Historial de comandos con flechas arriba/abajo. 'readline' es nativo en
# Linux/macOS; en Windows se usa 'pyreadline3' si esta instalado. Si no hay
# ninguno, el CLI sigue funcionando sin historial.
try:
    import readline  # noqa: F401
except ImportError:
    try:
        import pyreadline3  # noqa: F401
    except ImportError:
        pass

MASK32 = 0xFFFFFFFF


class RV32ISimulator:
    # -------------------------------------------------------------------------
    #  Estado arquitectural
    # -------------------------------------------------------------------------
    def __init__(self):
        self.pc = 0x00000000
        self.regs = [0] * 32          # 32 registros de 32 bits
        self.mem = {}                 # memoria dispersa: addr -> byte
        self.halted = False
        self.breakpoints = set()      # direcciones de parada para 'run'

    # -------------------------------------------------------------------------
    #  Carga del binario crudo en la direccion 0x00000000
    # -------------------------------------------------------------------------
    def load_binary(self, path, base=0x00000000):
        with open(path, "rb") as f:
            data = f.read()
        for i, b in enumerate(data):
            self.mem[base + i] = b
        return len(data)

    # -------------------------------------------------------------------------
    #  Acceso a memoria (Little-Endian)
    # -------------------------------------------------------------------------
    def read_byte(self, addr):
        return self.mem.get(addr & MASK32, 0)

    def write_byte(self, addr, value):
        self.mem[addr & MASK32] = value & 0xFF

    def read_mem(self, addr, n):
        """Lee n bytes en Little-Endian y devuelve el entero sin signo."""
        value = 0
        for i in range(n):
            value |= self.read_byte(addr + i) << (8 * i)
        return value

    def write_mem(self, addr, value, n):
        """Escribe n bytes en Little-Endian."""
        for i in range(n):
            self.write_byte(addr + i, (value >> (8 * i)) & 0xFF)

    # -------------------------------------------------------------------------
    #  Registros (x0 siempre 0)
    # -------------------------------------------------------------------------
    def set_reg(self, idx, value):
        if idx != 0:
            self.regs[idx] = value & MASK32

    def get_reg(self, idx):
        return self.regs[idx] & MASK32

    # -------------------------------------------------------------------------
    #  Utilidades de decodificacion
    # -------------------------------------------------------------------------
    @staticmethod
    def sign_extend(value, bits):
        """Extiende el signo de un valor de 'bits' de ancho."""
        sign = 1 << (bits - 1)
        return (value ^ sign) - sign

    @staticmethod
    def to_signed(value):
        """Interpreta un valor de 32 bits como entero con signo."""
        value &= MASK32
        return value - (1 << 32) if value & 0x80000000 else value

    # ---- Extraccion de inmediatos (ya extendidos en signo) -------------------
    def imm_i(self, inst):
        return self.sign_extend((inst >> 20) & 0xFFF, 12)

    def imm_s(self, inst):
        imm = ((inst >> 25) & 0x7F) << 5 | ((inst >> 7) & 0x1F)
        return self.sign_extend(imm, 12)

    def imm_b(self, inst):
        imm = (((inst >> 31) & 0x1) << 12 |
               ((inst >> 7) & 0x1) << 11 |
               ((inst >> 25) & 0x3F) << 5 |
               ((inst >> 8) & 0xF) << 1)
        return self.sign_extend(imm, 13)

    def imm_u(self, inst):
        return inst & 0xFFFFF000

    def imm_j(self, inst):
        imm = (((inst >> 31) & 0x1) << 20 |
               ((inst >> 12) & 0xFF) << 12 |
               ((inst >> 20) & 0x1) << 11 |
               ((inst >> 21) & 0x3FF) << 1)
        return self.sign_extend(imm, 21)

    # -------------------------------------------------------------------------
    #  Desensamblador: convierte una instruccion de 32 bits en texto legible.
    # -------------------------------------------------------------------------
    def disassemble(self, inst, pc):
        opcode = inst & 0x7F
        rd = (inst >> 7) & 0x1F
        funct3 = (inst >> 12) & 0x7
        rs1 = (inst >> 15) & 0x1F
        rs2 = (inst >> 20) & 0x1F
        funct7 = (inst >> 25) & 0x7F
        shamt = (inst >> 20) & 0x1F

        def r(n):
            return f"x{n}"

        # ---- LUI / AUIPC (tipo U) ----
        if opcode == 0x37:
            return f"lui {r(rd)}, 0x{(self.imm_u(inst) >> 12) & 0xFFFFF:X}"
        if opcode == 0x17:
            return f"auipc {r(rd)}, 0x{(self.imm_u(inst) >> 12) & 0xFFFFF:X}"

        # ---- JAL (tipo J) ----
        if opcode == 0x6F:
            target = (pc + self.imm_j(inst)) & MASK32
            return f"jal {r(rd)}, 0x{target:08X}"

        # ---- JALR (tipo I) ----
        if opcode == 0x67 and funct3 == 0x0:
            return f"jalr {r(rd)}, {self.imm_i(inst)}({r(rs1)})"

        # ---- Branches (tipo B) ----
        if opcode == 0x63:
            names = {0x0: "beq", 0x1: "bne", 0x4: "blt",
                     0x5: "bge", 0x6: "bltu", 0x7: "bgeu"}
            name = names.get(funct3)
            if name:
                target = (pc + self.imm_b(inst)) & MASK32
                return f"{name} {r(rs1)}, {r(rs2)}, 0x{target:08X}"

        # ---- Loads (tipo I) ----
        if opcode == 0x03:
            names = {0x0: "lb", 0x1: "lh", 0x2: "lw", 0x4: "lbu", 0x5: "lhu"}
            name = names.get(funct3)
            if name:
                return f"{name} {r(rd)}, {self.imm_i(inst)}({r(rs1)})"

        # ---- Stores (tipo S) ----
        if opcode == 0x23:
            names = {0x0: "sb", 0x1: "sh", 0x2: "sw"}
            name = names.get(funct3)
            if name:
                return f"{name} {r(rs2)}, {self.imm_s(inst)}({r(rs1)})"

        # ---- OP-IMM (tipo I) ----
        if opcode == 0x13:
            imm = self.imm_i(inst)
            if funct3 == 0x0:
                return f"addi {r(rd)}, {r(rs1)}, {imm}"
            if funct3 == 0x2:
                return f"slti {r(rd)}, {r(rs1)}, {imm}"
            if funct3 == 0x3:
                return f"sltiu {r(rd)}, {r(rs1)}, {imm}"
            if funct3 == 0x4:
                return f"xori {r(rd)}, {r(rs1)}, {imm}"
            if funct3 == 0x6:
                return f"ori {r(rd)}, {r(rs1)}, {imm}"
            if funct3 == 0x7:
                return f"andi {r(rd)}, {r(rs1)}, {imm}"
            if funct3 == 0x1 and funct7 == 0x00:
                return f"slli {r(rd)}, {r(rs1)}, {shamt}"
            if funct3 == 0x5 and funct7 == 0x00:
                return f"srli {r(rd)}, {r(rs1)}, {shamt}"
            if funct3 == 0x5 and funct7 == 0x20:
                return f"srai {r(rd)}, {r(rs1)}, {shamt}"

        # ---- OP (tipo R) ----
        if opcode == 0x33:
            table = {
                (0x0, 0x00): "add", (0x0, 0x20): "sub", (0x1, 0x00): "sll",
                (0x2, 0x00): "slt", (0x3, 0x00): "sltu", (0x4, 0x00): "xor",
                (0x5, 0x00): "srl", (0x5, 0x20): "sra", (0x6, 0x00): "or",
                (0x7, 0x00): "and",
            }
            name = table.get((funct3, funct7))
            if name:
                return f"{name} {r(rd)}, {r(rs1)}, {r(rs2)}"

        # ---- SYSTEM ----
        if opcode == 0x73 and funct3 == 0x0 and ((inst >> 20) & 0xFFF) == 0x0:
            return "ecall"

        return f".word 0x{inst:08X}  # (no reconocida)"

    # -------------------------------------------------------------------------
    #  Ciclo Fetch - Decode - Execute (una instruccion)
    # -------------------------------------------------------------------------
    def step(self):
        if self.halted:
            print("[CPU] Detenida. No se puede continuar.")
            return False

        # ---- Fetch ----
        inst = self.read_mem(self.pc, 4)
        cur_pc = self.pc
        next_pc = (self.pc + 4) & MASK32

        # Desensamblado de la instruccion en curso (calidad de vida / debugging).
        print(f"0x{cur_pc:08X}: {self.disassemble(inst, cur_pc)}")

        # ---- Decode (campos comunes) ----
        opcode = inst & 0x7F
        rd = (inst >> 7) & 0x1F
        funct3 = (inst >> 12) & 0x7
        rs1 = (inst >> 15) & 0x1F
        rs2 = (inst >> 20) & 0x1F
        funct7 = (inst >> 25) & 0x7F

        a = self.get_reg(rs1)
        b = self.get_reg(rs2)

        try:
            # ---- LUI ----
            if opcode == 0x37:
                self.set_reg(rd, self.imm_u(inst))

            # ---- AUIPC ----
            elif opcode == 0x17:
                self.set_reg(rd, (cur_pc + self.imm_u(inst)) & MASK32)

            # ---- JAL ----
            elif opcode == 0x6F:
                self.set_reg(rd, next_pc)
                next_pc = (cur_pc + self.imm_j(inst)) & MASK32

            # ---- JALR ----
            elif opcode == 0x67 and funct3 == 0x0:
                target = (a + self.imm_i(inst)) & MASK32
                self.set_reg(rd, next_pc)
                next_pc = target & ~1 & MASK32

            # ---- Branches ----
            elif opcode == 0x63:
                sa, sb = self.to_signed(a), self.to_signed(b)
                take = {
                    0x0: a == b,          # beq
                    0x1: a != b,          # bne
                    0x4: sa < sb,         # blt
                    0x5: sa >= sb,        # bge
                    0x6: a < b,           # bltu
                    0x7: a >= b,          # bgeu
                }.get(funct3)
                if take is None:
                    return self._invalid(inst, cur_pc)
                if take:
                    next_pc = (cur_pc + self.imm_b(inst)) & MASK32

            # ---- Loads ----
            elif opcode == 0x03:
                addr = (a + self.imm_i(inst)) & MASK32
                if funct3 == 0x0:        # lb
                    self.set_reg(rd, self.sign_extend(self.read_mem(addr, 1), 8))
                elif funct3 == 0x1:      # lh
                    self.set_reg(rd, self.sign_extend(self.read_mem(addr, 2), 16))
                elif funct3 == 0x2:      # lw
                    self.set_reg(rd, self.read_mem(addr, 4))
                elif funct3 == 0x4:      # lbu
                    self.set_reg(rd, self.read_mem(addr, 1))
                elif funct3 == 0x5:      # lhu
                    self.set_reg(rd, self.read_mem(addr, 2))
                else:
                    return self._invalid(inst, cur_pc)

            # ---- Stores ----
            elif opcode == 0x23:
                addr = (a + self.imm_s(inst)) & MASK32
                if funct3 == 0x0:        # sb
                    self.write_mem(addr, b, 1)
                elif funct3 == 0x1:      # sh
                    self.write_mem(addr, b, 2)
                elif funct3 == 0x2:      # sw
                    self.write_mem(addr, b, 4)
                else:
                    return self._invalid(inst, cur_pc)

            # ---- Operaciones con inmediato (OP-IMM) ----
            elif opcode == 0x13:
                imm = self.imm_i(inst)
                shamt = (inst >> 20) & 0x1F
                if funct3 == 0x0:        # addi
                    self.set_reg(rd, (a + imm) & MASK32)
                elif funct3 == 0x2:      # slti
                    self.set_reg(rd, 1 if self.to_signed(a) < imm else 0)
                elif funct3 == 0x3:      # sltiu
                    self.set_reg(rd, 1 if a < (imm & MASK32) else 0)
                elif funct3 == 0x4:      # xori
                    self.set_reg(rd, a ^ (imm & MASK32))
                elif funct3 == 0x6:      # ori
                    self.set_reg(rd, a | (imm & MASK32))
                elif funct3 == 0x7:      # andi
                    self.set_reg(rd, a & (imm & MASK32))
                elif funct3 == 0x1 and funct7 == 0x00:   # slli
                    self.set_reg(rd, (a << shamt) & MASK32)
                elif funct3 == 0x5 and funct7 == 0x00:   # srli
                    self.set_reg(rd, a >> shamt)
                elif funct3 == 0x5 and funct7 == 0x20:   # srai
                    self.set_reg(rd, self.to_signed(a) >> shamt)
                else:
                    return self._invalid(inst, cur_pc)

            # ---- Operaciones registro-registro (OP) ----
            elif opcode == 0x33:
                shamt = b & 0x1F
                if funct3 == 0x0 and funct7 == 0x00:     # add
                    self.set_reg(rd, (a + b) & MASK32)
                elif funct3 == 0x0 and funct7 == 0x20:   # sub
                    self.set_reg(rd, (a - b) & MASK32)
                elif funct3 == 0x1 and funct7 == 0x00:   # sll
                    self.set_reg(rd, (a << shamt) & MASK32)
                elif funct3 == 0x2 and funct7 == 0x00:   # slt
                    self.set_reg(rd, 1 if self.to_signed(a) < self.to_signed(b) else 0)
                elif funct3 == 0x3 and funct7 == 0x00:   # sltu
                    self.set_reg(rd, 1 if a < b else 0)
                elif funct3 == 0x4 and funct7 == 0x00:   # xor
                    self.set_reg(rd, a ^ b)
                elif funct3 == 0x5 and funct7 == 0x00:   # srl
                    self.set_reg(rd, a >> shamt)
                elif funct3 == 0x5 and funct7 == 0x20:   # sra
                    self.set_reg(rd, self.to_signed(a) >> shamt)
                elif funct3 == 0x6 and funct7 == 0x00:   # or
                    self.set_reg(rd, a | b)
                elif funct3 == 0x7 and funct7 == 0x00:   # and
                    self.set_reg(rd, a & b)
                else:
                    return self._invalid(inst, cur_pc)

            # ---- SYSTEM: ecall ----
            elif opcode == 0x73 and funct3 == 0x0 and ((inst >> 20) & 0xFFF) == 0x0:
                self._ecall()

            else:
                return self._invalid(inst, cur_pc)

        except Exception as e:  # proteccion: nunca crashear ante datos invalidos
            print(f"[ERROR] Excepcion al ejecutar 0x{inst:08X} "
                  f"en PC 0x{cur_pc:08X}: {e}")
            self.halted = True
            return False

        # ---- Write-back del PC + garantia x0 = 0 ----
        self.pc = next_pc & MASK32
        self.regs[0] = 0
        return True

    # -------------------------------------------------------------------------
    #  Syscalls estilo SPIM/CPUlator (servicio seleccionado por a7 = x17)
    # -------------------------------------------------------------------------
    def _ecall(self):
        service = self.get_reg(17)   # a7
        if service == 1:             # print_int
            print(self.to_signed(self.get_reg(10)), end="")   # a0
        elif service == 4:           # print_string
            addr = self.get_reg(10)  # a0
            chars = []
            while True:
                byte = self.read_byte(addr)
                if byte == 0:
                    break
                chars.append(chr(byte))
                addr += 1
            print("".join(chars), end="")
        elif service == 10:          # exit
            self.halted = True
            print("[ecall] exit")
        else:
            print(f"[ecall] servicio no soportado: a7={service}")

    def _invalid(self, inst, pc):
        print(f"[ERROR] Instruccion invalida/no soportada: "
              f"0x{inst:08X} en PC 0x{pc:08X}")
        self.halted = True
        return False


# =============================================================================
#  Interfaz de linea de comandos (CLI)
# =============================================================================
ABI = ["zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2",
       "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
       "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7",
       "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6"]


def parse_reg(tok):
    """Convierte 'x5', '5' o un alias ABI ('a0', 'sp', ...) en un indice 0..31."""
    t = tok.lower()
    if t == "fp":
        return 8
    if t in ABI:
        return ABI.index(t)
    if t.startswith("x"):
        t = t[1:]
    if t.isdigit() and 0 <= int(t) <= 31:
        return int(t)
    return None


def parse_addr(tok):
    """Convierte una direccion hex (0x...) o decimal en entero."""
    try:
        return int(tok, 0)
    except ValueError:
        return None


def cmd_regs(sim, args):
    if not args:
        for i in range(32):
            print(f"x{i:<2} = 0x{sim.get_reg(i):08X}")
        return
    for tok in args:
        idx = parse_reg(tok)
        if idx is None:
            print(f"[?] Registro invalido: {tok}")
        else:
            print(f"x{idx:<2} = 0x{sim.get_reg(idx):08X}")


def cmd_mem(sim, args):
    if len(args) < 1:
        print("Uso: mem <addr_inicio> [addr_fin]")
        return
    start = parse_addr(args[0])
    if start is None:
        print(f"[?] Direccion invalida: {args[0]}")
        return
    end = start
    if len(args) >= 2:
        end = parse_addr(args[1])
        if end is None:
            print(f"[?] Direccion invalida: {args[1]}")
            return
    if end < start:
        print("[?] Rango invalido (fin < inicio).")
        return
    bytes_str = " ".join(f"{sim.read_byte(a):02X}" for a in range(start, end + 1))
    print(f"Memoria (0x{start:04X}-0x{end:04X}): {bytes_str}")


def cmd_run(sim):
    """Ejecuta de forma continua hasta halt, instruccion invalida o breakpoint."""
    if sim.halted:
        print("[CPU] Detenida. Nada que ejecutar.")
        return
    while not sim.halted:
        if not sim.step():          # instruccion invalida o fallo -> pausa
            return
        if sim.pc in sim.breakpoints:
            print(f"[break] Ejecucion pausada en breakpoint 0x{sim.pc:08X}")
            return
    print("[run] CPU detenida (halted).")


def cmd_break(sim, args):
    """break <addr>  añade un breakpoint; sin argumentos lista los existentes."""
    if not args:
        if sim.breakpoints:
            print("Breakpoints: " +
                  ", ".join(f"0x{a:08X}" for a in sorted(sim.breakpoints)))
        else:
            print("No hay breakpoints definidos.")
        return
    addr = parse_addr(args[0])
    if addr is None:
        print(f"[?] Direccion invalida: {args[0]}")
        return
    sim.breakpoints.add(addr & MASK32)
    print(f"[OK] Breakpoint añadido en 0x{addr & MASK32:08X}")


def print_help():
    print(
        "Comandos:\n"
        "  step                 Ejecuta una instruccion (Fetch-Decode-Execute).\n"
        "  run                  Ejecuta hasta halt, instruccion invalida o breakpoint.\n"
        "  break [addr]         Añade un breakpoint (sin args: lista los actuales).\n"
        "  pc                   Muestra el PC actual en hexadecimal.\n"
        "  regs [rN ...]        Muestra registros (todos si no se especifica).\n"
        "  mem <ini> [fin]      Volcado de memoria en bytes hexadecimales.\n"
        "  help                 Muestra esta ayuda.\n"
        "  exit                 Termina el simulador."
    )


def main():
    if len(sys.argv) < 2:
        print("Uso: python3 rv32i_sim.py <archivo.bin>")
        sys.exit(1)

    sim = RV32ISimulator()
    try:
        n = sim.load_binary(sys.argv[1], 0x00000000)
        print(f"[OK] Cargados {n} bytes desde {sys.argv[1]} en 0x00000000")
    except OSError as e:
        print(f"[ERROR] No se pudo abrir el binario: {e}")
        sys.exit(1)

    print("Simulador RV32I  -  escriba 'help' para ver los comandos.")

    while True:
        try:
            line = input("(rv32i) ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        parts = line.split()
        cmd, args = parts[0].lower(), parts[1:]

        if cmd in ("exit", "quit", "q"):
            break
        elif cmd in ("step", "s"):
            sim.step()
        elif cmd in ("run", "r"):
            cmd_run(sim)
        elif cmd in ("break", "b"):
            cmd_break(sim, args)
        elif cmd == "pc":
            print(f"PC = 0x{sim.pc:08X}")
        elif cmd in ("regs", "reg"):
            cmd_regs(sim, args)
        elif cmd == "mem":
            cmd_mem(sim, args)
        elif cmd in ("help", "h", "?"):
            print_help()
        else:
            print(f"[?] Comando desconocido: {cmd}  (use 'help')")

    print("Saliendo. Hasta luego.")


if __name__ == "__main__":
    main()
